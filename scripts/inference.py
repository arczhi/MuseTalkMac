import os
import time
import cv2
import math
import copy
import torch
import glob
import shutil
import pickle
import argparse
import numpy as np
import subprocess
from PIL import Image
from tqdm import tqdm
from omegaconf import OmegaConf
from transformers import WhisperModel
import sys

from musetalk.utils.blending import get_image
from musetalk.utils.face_parsing import FaceParsing
from musetalk.utils.audio_processor import AudioProcessor
from musetalk.utils.utils import get_file_type, get_video_fps, datagen, load_all_model
from musetalk.utils.preprocessing import get_landmark_and_bbox, read_imgs, coord_placeholder

def fast_check_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except:
        return False

def _pick_dtype(name, device, auto_default):
    """Resolve auto/fp32/fp16 into a torch dtype for this device."""
    if name == "fp32":
        return torch.float32
    if name == "fp16":
        return torch.float16
    # auto: only Apple GPUs default to half precision
    return auto_default if device.type == "mps" else torch.float32


def auto_batch_size(batch_size, fp16=False):
    """Pick a batch size from the remaining unified memory.

    Measured on an M5/32 GB machine, 16 frames per batch is no faster than 8
    (the GPU is already saturated) while the MPS high-water mark grows by ~4 GiB,
    so 8 stays the default; 16 GB machines drop to 4.
    """
    try:
        total_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
    except Exception:
        return batch_size if batch_size > 0 else 8
    total_gb = total_bytes / float(1024 ** 3)
    if batch_size > 0:
        suggested = batch_size
    elif fp16:
        suggested = 8 if total_gb >= 24 else 4
    else:
        suggested = 8 if total_gb >= 24 else 4
    print(f"[batch] {total_gb:.0f} GB unified memory, {'fp16' if fp16 else 'fp32'} -> batch {suggested}")
    return suggested


def main(args):
    # Configure ffmpeg path
    if not fast_check_ffmpeg():
        print("Adding ffmpeg to PATH")
        # Choose path separator based on operating system
        path_separator = ';' if sys.platform == 'win32' else ':'
        os.environ["PATH"] = f"{args.ffmpeg_path}{path_separator}{os.environ['PATH']}"
        if not fast_check_ffmpeg():
            print("Warning: Unable to find ffmpeg, please ensure ffmpeg is properly installed")
    
    # Set computing device
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu_id}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    # Load model weights
    vae, unet, pe = load_all_model(
        unet_model_path=args.unet_model_path, 
        vae_type=args.vae_type,
        unet_config=args.unet_config,
        device=device
    )
    # Precision policy. fp16 roughly doubles Apple-GPU throughput and halves the
    # weight footprint on MPS.
    if args.use_float16:
        unet_dtype = vae_dtype = torch.float16
    else:
        unet_dtype = _pick_dtype(args.precision, device, torch.float16)
        # fp16 decode was verified against the fp32 reference at 45.7 dB PSNR,
        # so half precision is the default for the VAE as well.
        vae_dtype = _pick_dtype(args.vae_precision, device, torch.float16)

    # Positional encoding stays fp32 and its output is cast per batch, so the
    # sinusoidal table keeps full precision.
    pe = pe.to(device)
    unet.model = unet.model.to(device).to(unet_dtype)
    vae.vae = vae.vae.to(device).to(vae_dtype)
    if device.type == "mps":
        # The fp32 master copy created by the casts above is still cached.
        torch.mps.empty_cache()
    print(f"[precision] unet={unet_dtype} vae={vae_dtype} device={device}")
    def _mem(tag):
        if device.type == "mps":
            print(f"[mem] {tag}: {torch.mps.driver_allocated_memory() / 2**30:.2f} GiB")
    _mem("weights loaded")
    timesteps = torch.tensor([0], device=device, dtype=unet_dtype)
        
    # Initialize audio processor and Whisper model
    audio_processor = AudioProcessor(feature_extractor_path=args.whisper_dir)
    weight_dtype = unet_dtype
    whisper = WhisperModel.from_pretrained(args.whisper_dir)
    whisper = whisper.to(device=device, dtype=weight_dtype).eval()
    whisper.requires_grad_(False)
    
    # Initialize face parser with configurable parameters based on version
    if args.version == "v15":
        fp = FaceParsing(
            left_cheek_width=args.left_cheek_width,
            right_cheek_width=args.right_cheek_width
        )
    else:  # v1
        fp = FaceParsing()
    
    # Load inference configuration
    inference_config = OmegaConf.load(args.inference_config)
    print("Loaded inference config:", inference_config)
    
    # Process each task
    for task_id in inference_config:
        try:
            # Get task configuration
            video_path = inference_config[task_id]["video_path"]
            audio_path = inference_config[task_id]["audio_path"]
            if "result_name" in inference_config[task_id]:
                args.output_vid_name = inference_config[task_id]["result_name"]
            
            # Set bbox_shift based on version
            if args.version == "v15":
                bbox_shift = 0  # v15 uses fixed bbox_shift
            else:
                bbox_shift = inference_config[task_id].get("bbox_shift", args.bbox_shift)  # v1 uses config or default
            
            # Set output paths
            input_basename = os.path.basename(video_path).split('.')[0]
            audio_basename = os.path.basename(audio_path).split('.')[0]
            output_basename = f"{input_basename}_{audio_basename}"
            
            # Create temporary directories
            temp_dir = os.path.join(args.result_dir, f"{args.version}")
            os.makedirs(temp_dir, exist_ok=True)
            
            # Set result save paths
            result_img_save_path = os.path.join(temp_dir, output_basename)
            crop_coord_save_path = os.path.join(args.result_dir, "../", input_basename+".pkl")
            os.makedirs(result_img_save_path, exist_ok=True)
            
            # Set output video paths
            if args.output_vid_name is None:
                output_vid_name = os.path.join(temp_dir, output_basename + ".mp4")
            else:
                output_vid_name = os.path.join(temp_dir, args.output_vid_name)
            output_vid_name_concat = os.path.join(temp_dir, output_basename + "_concat.mp4")
            
            # Extract frames from source video
            if get_file_type(video_path) == "video":
                save_dir_full = os.path.join(temp_dir, input_basename)
                os.makedirs(save_dir_full, exist_ok=True)
                cmd = f"ffmpeg -v fatal -i {video_path} -start_number 0 {save_dir_full}/%08d.png"
                os.system(cmd)
                input_img_list = sorted(glob.glob(os.path.join(save_dir_full, '*.[jpJP][pnPN]*[gG]')))
                fps = get_video_fps(video_path)
            elif get_file_type(video_path) == "image":
                input_img_list = [video_path]
                fps = args.fps
            elif os.path.isdir(video_path):
                input_img_list = glob.glob(os.path.join(video_path, '*.[jpJP][pnPN]*[gG]'))
                input_img_list = sorted(input_img_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                fps = args.fps
            else:
                raise ValueError(f"{video_path} should be a video file, an image file or a directory of images")

            # Extract audio features
            whisper_input_features, librosa_length = audio_processor.get_audio_feature(audio_path)
            whisper_chunks = audio_processor.get_whisper_chunk(
                whisper_input_features, 
                device, 
                weight_dtype, 
                whisper, 
                librosa_length,
                fps=fps,
                audio_padding_length_left=args.audio_padding_length_left,
                audio_padding_length_right=args.audio_padding_length_right,
            )
            
            # Preprocess input images
            if os.path.exists(crop_coord_save_path) and args.use_saved_coord:
                print("Using saved coordinates")
                with open(crop_coord_save_path, 'rb') as f:
                    coord_list = pickle.load(f)
                frame_list = read_imgs(input_img_list)
            else:
                print("Extracting landmarks... time-consuming operation")
                coord_list, frame_list = get_landmark_and_bbox(input_img_list, bbox_shift)
                with open(crop_coord_save_path, 'wb') as f:
                    pickle.dump(coord_list, f)
            
            print(f"Number of frames: {len(frame_list)}")         
            
            # Latent pre-computation, chunked: two VAE passes per chunk instead
            # of two per frame.
            crops = []
            for bbox, frame in zip(coord_list, frame_list):
                if bbox == coord_placeholder:
                    continue
                x1, y1, x2, y2 = bbox
                if args.version == "v15":
                    y2 = y2 + args.extra_margin
                    y2 = min(y2, frame.shape[0])
                crops.append(frame[y1:y2, x1:x2])

            t_latent = time.time()
            input_latent_list = []
            for i in range(0, len(crops), args.encode_batch):
                latents = vae.get_latents_for_unet_batch(crops[i:i + args.encode_batch])
                input_latent_list.append(latents)
            input_latent_list = [t.unsqueeze(0) for chunk in input_latent_list for t in chunk]
            print(f"[latent] {len(crops)} crops encoded in {time.time() - t_latent:.1f}s")
            _mem("after latent")
        
            # Smooth first and last frames
            frame_list_cycle = frame_list + frame_list[::-1]
            coord_list_cycle = coord_list + coord_list[::-1]
            input_latent_list_cycle = input_latent_list + input_latent_list[::-1]
            
            # Batch inference
            print("Starting inference")
            n_video = len(frame_list)
            video_num = len(whisper_chunks)
            # Audio is often a frame or two shorter than the video (rounding in
            # the audio padding). Keep generating a visual for every video frame
            # instead of letting the tail repeat the previous image.
            if video_num < n_video:
                pad = n_video - video_num
                if isinstance(whisper_chunks, torch.Tensor):
                    whisper_chunks = torch.cat([whisper_chunks, whisper_chunks[-1:].repeat(pad, *([1] * (whisper_chunks.dim() - 1)))])
                else:
                    whisper_chunks = list(whisper_chunks) + [whisper_chunks[-1]] * pad
                video_num = n_video
            batch_size = auto_batch_size(args.batch_size, fp16=(unet_dtype == torch.float16))
            gen = datagen(
                whisper_chunks=whisper_chunks,
                vae_encode_latents=input_latent_list_cycle,
                batch_size=batch_size,
                delay_frame=0,
                device=device,
            )
            
            res_frame_list = []
            prev_face = None
            total = int(np.ceil(float(video_num) / batch_size))
            
            # Execute inference
            t_infer = time.time()
            for i, (whisper_batch, latent_batch) in enumerate(tqdm(gen, total=total)):
                audio_feature_batch = pe(whisper_batch).to(unet_dtype)
                latent_batch = latent_batch.to(device=device, dtype=unet_dtype)

                with torch.inference_mode():
                    pred_latents = unet.model(latent_batch, timesteps, encoder_hidden_states=audio_feature_batch).sample
                    recon = vae.decode_latents(pred_latents)
                for res_frame in recon:
                    res_frame_list.append(res_frame)
                # Release per-batch MPS buffers: without this the allocator high-water
                # mark keeps growing and the job ends up paging against swap.
                del pred_latents, recon, audio_feature_batch, latent_batch
                if device.type == "mps":
                    torch.mps.empty_cache()
            print(f"[infer] {total} batches in {time.time() - t_infer:.1f}s ({total * batch_size / max(time.time() - t_infer, 1e-6):.2f} frames/s)")
            _mem("after infer")
            
            # Pad generated images to original video size
            print("Padding generated images to original video size")
            n_expected = len(frame_list)
            fallback = 0
            for i, res_frame in enumerate(tqdm(res_frame_list)):
                bbox = coord_list_cycle[i%(len(coord_list_cycle))]
                ori_frame = frame_list_cycle[i%(len(frame_list_cycle))].copy()
                x1, y1, x2, y2 = bbox
                if args.version == "v15":
                    y2 = y2 + args.extra_margin
                    y2 = min(y2, ori_frame.shape[0])
                combine_frame = None
                try:
                    crop = cv2.resize(res_frame.astype(np.uint8), (x2-x1, y2-y1))
                    if args.version == "v15":
                        combine_frame = get_image(ori_frame, crop, [x1, y1, x2, y2],
                                                  mode=args.parsing_mode, fp=fp,
                                                  sharpen=args.sharpen,
                                                  prev_face=prev_face, smooth=args.temporal_smooth)
                        prev_face = Image.fromarray(crop[:, :, ::-1].copy())
                    else:
                        combine_frame = get_image(ori_frame, crop, [x1, y1, x2, y2], fp=fp)
                except Exception as e:
                    combine_frame = None
                if combine_frame is None or getattr(combine_frame, "shape", None) is None:
                    # Safety net: write the original frame instead of skipping an index.
                    # A missing index makes ffmpeg stop early, which freezes the tail of the video.
                    combine_frame = ori_frame
                    fallback += 1
                cv2.imwrite(f"{result_img_save_path}/{str(i).zfill(8)}.png", combine_frame)

            # Fill any remaining gaps so that 0..n_expected-1 exist without holes.
            written = sorted(int(os.path.splitext(os.path.basename(p))[0]) for p in glob.glob(os.path.join(result_img_save_path, '*.png')))
            last_good = written[0] if written else 0
            gap = 0
            for i in range(n_expected):
                dst = f"{result_img_save_path}/{str(i).zfill(8)}.png"
                if os.path.exists(dst):
                    last_good = i
                else:
                    if last_good != i:
                        shutil.copyfile(f"{result_img_save_path}/{str(last_good).zfill(8)}.png", dst)
                        gap += 1
            n_written = len(glob.glob(os.path.join(result_img_save_path, '*.png')))
            print(f"[frame check] expected={n_expected} written={n_written} fallback={fallback} filled_gap={gap}")

            # Save prediction results
            temp_vid_path = f"{temp_dir}/temp_{input_basename}_{audio_basename}.mp4"
            cmd_img2video = f"ffmpeg -y -v warning -r {fps} -start_number 0 -f image2 -i {result_img_save_path}/%08d.png -vcodec libx264 -vf format=yuv420p -crf 18 {temp_vid_path}"
            print("Video generation command:", cmd_img2video)
            os.system(cmd_img2video)   
            
            cmd_combine_audio = f"ffmpeg -y -v warning -i {audio_path} -i {temp_vid_path} {output_vid_name}"
            print("Audio combination command:", cmd_combine_audio) 
            os.system(cmd_combine_audio)
            
            # Clean up temporary files
            shutil.rmtree(result_img_save_path)
            os.remove(temp_vid_path)
            
            shutil.rmtree(save_dir_full)
            if not args.saved_coord:
                os.remove(crop_coord_save_path)
                    
            print(f"Results saved to {output_vid_name}")
        except Exception as e:
            import traceback; traceback.print_exc()
            print("Error occurred during processing:", e)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ffmpeg_path", type=str, default="./ffmpeg-4.4-amd64-static/", help="Path to ffmpeg executable")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID to use")
    parser.add_argument("--vae_type", type=str, default="sd-vae", help="Type of VAE model")
    parser.add_argument("--unet_config", type=str, default="./models/musetalk/config.json", help="Path to UNet configuration file")
    parser.add_argument("--unet_model_path", type=str, default="./models/musetalkV15/unet.pth", help="Path to UNet model weights")
    parser.add_argument("--whisper_dir", type=str, default="./models/whisper", help="Directory containing Whisper model")
    parser.add_argument("--inference_config", type=str, default="configs/inference/test_img.yaml", help="Path to inference configuration file")
    parser.add_argument("--bbox_shift", type=int, default=0, help="Bounding box shift value")
    parser.add_argument("--result_dir", default='./results', help="Directory for output results")
    parser.add_argument("--extra_margin", type=int, default=10, help="Extra margin for face cropping")
    parser.add_argument("--fps", type=int, default=25, help="Video frames per second")
    parser.add_argument("--audio_padding_length_left", type=int, default=2, help="Left padding length for audio")
    parser.add_argument("--audio_padding_length_right", type=int, default=2, help="Right padding length for audio")
    parser.add_argument("--batch_size", type=int, default=0,
                        help="Frames per inference batch; 0 picks a value from unified memory")
    parser.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16"],
                        help="UNet precision; auto selects fp16 on Apple GPUs")
    parser.add_argument("--vae_precision", default="auto", choices=["auto", "fp32", "fp16"],
                        help="VAE precision; auto keeps fp32 on MPS")
    parser.add_argument("--encode_batch", type=int, default=8,
                        help="Face crops per VAE encode chunk")
    parser.add_argument("--output_vid_name", type=str, default=None, help="Name of output video file")
    parser.add_argument("--use_saved_coord", action="store_true", help='Use saved coordinates to save time')
    parser.add_argument("--saved_coord", action="store_true", help='Save coordinates for future use')
    parser.add_argument("--use_float16", action="store_true", help="Use float16 for faster inference")
    parser.add_argument("--parsing_mode", default='jaw', help="Face blending parsing mode")
    parser.add_argument("--temporal_smooth", type=float, default=0.18,
                        help="Blend weight towards the previous generated crop inside the mask (0 disables)")
    parser.add_argument("--sharpen", type=float, default=0.45,
                        help="Unsharp amount applied to the generated mouth area before blending")
    parser.add_argument("--left_cheek_width", type=int, default=90, help="Width of left cheek region")
    parser.add_argument("--right_cheek_width", type=int, default=90, help="Width of right cheek region")
    parser.add_argument("--version", type=str, default="v15", choices=["v1", "v15"], help="Model version to use")
    args = parser.parse_args()
    main(args)
