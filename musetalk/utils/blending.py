from PIL import Image
import numpy as np
import cv2
import copy


def get_crop_box(box, expand):
    x, y, x1, y1 = box
    x_c, y_c = (x+x1)//2, (y+y1)//2
    w, h = x1-x, y1-y
    s = int(max(w, h)//2*expand)
    crop_box = [x_c-s, y_c-s, x_c+s, y_c+s]
    return crop_box, s


def face_seg(image, mode="raw", fp=None):
    """
    Run face parsing and produce a mask for the face region.

    Args:
        image (PIL.Image): input image.

    Returns:
        PIL.Image: mask of the face region.
    """
    seg_image = fp(image, mode=mode)  # run the FaceParsing model
    if seg_image is None:
        print("error, no person_segment")  # no face was parsed
        return None

    seg_image = seg_image.resize(image.size)  # resize the mask back to the input size
    return seg_image


def _sharpen_masked(face_rgb, mask_np, amount):
    """Unsharp-mask the generated pixels that will actually be pasted.

    The 256 px VAE bottleneck leaves lips soft, and soft lips read as
    "deforming" once they move. A small unsharp pass restores the lip edge
    without touching the pixels that stay from the source frame.
    """
    if amount <= 0:
        return face_rgb
    soft = cv2.GaussianBlur(face_rgb, (0, 0), 2.6)
    sharp = cv2.addWeighted(face_rgb, 1.0 + amount, soft, -amount, 0)
    weight = np.clip(mask_np / 255.0, 0.0, 1.0)[..., None]
    out = face_rgb.astype(np.float32) * (1 - weight) + sharp.astype(np.float32) * weight
    return np.clip(out, 0, 255).astype(np.uint8)


def get_image(image, face, face_box, upper_boundary_ratio=0.5, expand=1.5, mode="raw", fp=None,
              sharpen=0.0, prev_face=None, smooth=0.0):
    """
    Paste the generated face back onto the original frame and blend it in.

    Args:
        image (numpy.ndarray): original frame (body and background).
        face (numpy.ndarray): generated face crop.
        face_box (tuple): face box as (x, y, x1, y1).
        upper_boundary_ratio (float): how much of the crop is driven by the new face.
        expand (float): expansion factor for the paste region.
        mode: how the blending mask is built (raw or jaw). 

    Returns:
        numpy.ndarray: blended frame.
    """
    # numpy -> PIL
    body = Image.fromarray(image[:, :, ::-1])  # full frame
    face = Image.fromarray(face[:, :, ::-1])  # generated face

    x, y, x1, y1 = face_box  # face box
    crop_box, s = get_crop_box(face_box, expand)  # expanded paste region
    x_s, y_s, x_e, y_e = crop_box  # paste region bounds
    face_position = (x, y)  # face position in the frame

    # crop the expanded face region from the frame
    face_large = body.crop(crop_box)
        
    ori_shape = face_large.size  # size of the expanded crop

    # parse the expanded crop to build the mask
    mask_image = face_seg(face_large, mode=mode, fp=fp)
    
    mask_small = mask_image.crop((x - x_s, y - y_s, x1 - x_s, y1 - y_s))  # keep only the face part of the mask
    
    mask_image = Image.new('L', ori_shape, 0)  # start from an all-black mask
    mask_image.paste(mask_small, (x - x_s, y - y_s, x1 - x_s, y1 - y_s))  # paste the face mask into it
    
    
    # keep the speaking part of the face only
    width, height = mask_image.size
    top_boundary = int(height * upper_boundary_ratio)  # boundary between generated and original pixels
    # The old code cut the mask with a hard horizontal edge, which left a
    # visible line across the face; a short vertical ramp feathers it instead.
    mask_np = np.asarray(mask_image, dtype=np.float32)
    ramp_h = max(8, int(height * 0.12))
    rows = np.arange(height, dtype=np.float32)
    ramp = np.clip((rows - (top_boundary - ramp_h)) / float(2 * ramp_h), 0.0, 1.0)
    mask_np = mask_np * ramp[:, None]
    modified_mask_image = Image.fromarray(np.clip(mask_np, 0, 255).astype(np.uint8))
    
    
    # blur the mask so the seam is soft
    blur_kernel_size = int(0.05 * ori_shape[0] // 2 * 2) + 1  # blur kernel
    mask_array = cv2.GaussianBlur(np.array(modified_mask_image), (blur_kernel_size, blur_kernel_size), 0)
    #mask_array = np.array(modified_mask_image)
    mask_image = Image.fromarray(mask_array)  # back to PIL
    
    # MuseTalk has no temporal model, so the mouth can pop between raw shapes
    # from one frame to the next. A light blend with the previous generated
    # crop (inside the mask only) damps that pop without touching the source.
    if prev_face is not None and smooth > 0:
        prev_np = np.array(prev_face)
        cur = np.array(face).astype(np.float32)
        if prev_np.shape == cur.shape:
            # Weight lives in the generated-crop space, so reuse the face part
            # of the parsing mask and soften it.
            weight_map = np.array(mask_small.resize((cur.shape[1], cur.shape[0])), dtype=np.float32)
            weight_map = cv2.GaussianBlur(weight_map, (0, 0), 3.0)
            # Only the lower half of the crop is damped: above the mouth the
            # previous crop would smear blinks and gaze.
            h = cur.shape[0]
            rows = np.arange(h, dtype=np.float32)
            vramp = np.clip((rows - 0.38 * h) / (0.12 * h), 0.0, 1.0)
            weight = (weight_map / 255.0 * vramp[:, None] * smooth)[..., None]
            mixed = cur * (1 - weight) + prev_np.astype(np.float32) * weight
            face = Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8))

    # The generated crop and the source frame usually differ slightly in tone,
    # which makes the pasted patch visible. Match the generated region to the
    # original in LAB space (statistics taken inside the mask only) first, then
    # sharpen the pasted area only, which keeps the source pixels untouched.
    face_np = np.array(face)
    ref_np = np.array(body.crop((x, y, x1, y1)))
    mask_face = np.asarray(mask_small, dtype=np.float32)  # mask in face-crop space
    if face_np.shape[:2] == ref_np.shape[:2] and mask_face.shape[:2] == face_np.shape[:2]:
        use = mask_face > 20
        if use.sum() > 1000:
            face_lab = cv2.cvtColor(face_np, cv2.COLOR_RGB2LAB).astype(np.float32)
            ref_lab = cv2.cvtColor(ref_np, cv2.COLOR_RGB2LAB).astype(np.float32)
            for c in range(3):
                src = face_lab[..., c][use]
                dst = ref_lab[..., c][use]
                src_std = float(src.std()) or 1.0
                scale = float(dst.std()) / src_std
                scale = min(max(scale, 0.7), 1.4)
                face_lab[..., c] = (face_lab[..., c] - src.mean()) * scale + dst.mean()
            face_lab = np.clip(face_lab, 0, 255).astype(np.uint8)
            face_rgb = cv2.cvtColor(face_lab, cv2.COLOR_LAB2RGB)
            face_rgb = _sharpen_masked(face_rgb, mask_face, sharpen)
            face = Image.fromarray(face_rgb)

    # paste the generated face into the expanded crop
    face_large.paste(face, (x - x_s, y - y_s, x1 - x_s, y1 - y_s))
    
    body.paste(face_large, crop_box[:2], mask_image)
    
    body = np.array(body)  # PIL -> numpy

    return body[:, :, ::-1]  # return BGR (the frame is stored BGR)


def get_image_blending(image, face, face_box, mask_array, crop_box):
    body = Image.fromarray(image[:,:,::-1])
    face = Image.fromarray(face[:,:,::-1])

    x, y, x1, y1 = face_box
    x_s, y_s, x_e, y_e = crop_box
    face_large = body.crop(crop_box)

    mask_image = Image.fromarray(mask_array)
    mask_image = mask_image.convert("L")
    face_large.paste(face, (x-x_s, y-y_s, x1-x_s, y1-y_s))
    body.paste(face_large, crop_box[:2], mask_image)
    body = np.array(body)
    return body[:,:,::-1]


def get_image_prepare_material(image, face_box, upper_boundary_ratio=0.5, expand=1.5, fp=None, mode="raw"):
    body = Image.fromarray(image[:,:,::-1])

    x, y, x1, y1 = face_box
    #print(x1-x,y1-y)
    crop_box, s = get_crop_box(face_box, expand)
    x_s, y_s, x_e, y_e = crop_box

    face_large = body.crop(crop_box)
    ori_shape = face_large.size

    mask_image = face_seg(face_large, mode=mode, fp=fp)
    mask_small = mask_image.crop((x-x_s, y-y_s, x1-x_s, y1-y_s))
    mask_image = Image.new('L', ori_shape, 0)
    mask_image.paste(mask_small, (x-x_s, y-y_s, x1-x_s, y1-y_s))

    # keep upper_boundary_ratio of talking area
    width, height = mask_image.size
    top_boundary = int(height * upper_boundary_ratio)
    modified_mask_image = Image.new('L', ori_shape, 0)
    modified_mask_image.paste(mask_image.crop((0, top_boundary, width, height)), (0, top_boundary))

    blur_kernel_size = int(0.1 * ori_shape[0] // 2 * 2) + 1
    mask_array = cv2.GaussianBlur(np.array(modified_mask_image), (blur_kernel_size, blur_kernel_size), 0)
    return mask_array, crop_box
