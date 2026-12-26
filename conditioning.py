"""RelayVSR Conditioning with two modes. The mode travels inside the latent, RelayVSR Plus Decode follows it.

fast       ComfyUI's own keyframes, one every 15 frames
steady     a keyframe every 7 frames; the decoder then steadies the detail between them
In both, a keyframe moves by one frame where that source frame is clearly sharper."""
import torch
import torch.nn.functional as F

META_KEYFRAMES = "relayvsr_keyframes"
META_MODE = "relayvsr_mode"
FAST, STEADY = MODES = ("fast", "steady")
DENSE_INTERVAL = 7


def fixed(frames, interval):
    if frames < 1:
        raise ValueError("RelayVSR needs at least one frame.")
    return list(range(0, frames - 1, interval)) + [frames - 1]


def detail(frame):
    """how much fine detail every 32 px tile of a [H,W,3] frame holds, as a log: each part of the picture counts alike, so a
    subtitle that comes or goes does not decide"""
    y = (frame[..., :3].float() @ torch.tensor((0.299, 0.587, 0.114), device=frame.device))[None, None]
    fine, coarse = [F.avg_pool2d(y, k, 1, k // 2, count_include_pad=False) for k in (3, 7)]
    return torch.log(F.avg_pool2d((fine - coarse).abs(), 32, ceil_mode=True) + 0.002).flatten()


def sharpest(images, refs):
    """Moves a keyframe by one frame where that source frame is clearly sharper. Compressed or moving video has softer frames
    in between; a keyframe on one of them comes out soft, and with it all frames that take their detail from it."""
    last, out = len(images) - 1, []
    for r in refs:
        best, most = r, 0.02                                    # at least 2 percent sharper
        if 0 < r < last:
            own = detail(images[r])
            for i in (r - 1, r + 1):
                near = detail(images[i]) if 0 < i < last else own
                more = float((near - own).mean())
                if more > most and float(F.cosine_similarity(near - near.mean(), own - own.mean(), dim=0)) > 0.5:     # same shot
                    best, most = i, more
        out.append(best)
    return out


class RelayVSRPlusConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "images": ("IMAGE", {"tooltip": "The source video at its own size. Connect the same images to RelayVSR Plus Decode."}),
            "mode": (list(MODES), {"default": FAST, "tooltip":
                     "fast: works like the original RelayVSR (a keyframe every 15 frames) but decodes quicker. Start with this one. "
                     "steady: a keyframe every 7 frames, and the decoder keeps fine texture from pulsing. Clearly slower, not sharper."}),
        }}

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "latent")
    FUNCTION = "execute"
    CATEGORY = "RelayVSR Plus"
    DESCRIPTION = "Replaces ComfyUI's RelayVSRConditioning. Sample with 1 step at cfg 1, decode with RelayVSR Plus Decode."

    def execute(self, model, images, mode=FAST):
        import comfy.model_management as mm
        from comfy.ldm.wan import model_vsr
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}.")
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("Expected an IMAGE batch [frames,H,W,C].")
        dm = getattr(getattr(model, "model", None), "diffusion_model", None)
        if not hasattr(dm, "positive_conditioning") or not hasattr(dm, "latent_stride"):
            raise TypeError("Connect the RelayVSR diffusion model, not an ordinary Wan or image model.")
        n = int(images.shape[0])
        native = list(map(int, model_vsr.relay_keyframes(n)))
        refs = sharpest(images, native if mode == FAST else fixed(n, DENSE_INTERVAL))
        # ---- body of ComfyUI's RelayVSRConditioning.execute (comfy_extras/nodes_wan.py), with our keyframe list ----
        positive = [[dm.positive_conditioning.unsqueeze(0).clone(), {"lq_images": images[refs]}]]
        size = model_vsr.relay_latent_size(images.shape[1], images.shape[2], dm.latent_stride)
        latent = torch.zeros([1, model.model.latent_format.latent_channels, len(refs), *size], device=mm.intermediate_device())
        # ---- end ----
        out = {"samples": latent, META_MODE: mode}
        if refs != native:
            out[META_KEYFRAMES] = refs
        print(f"[RelayVSR Plus Conditioning] {n} frames, {mode}: {len(refs)} keyframes {refs}", flush=True)
        return (positive, out)
