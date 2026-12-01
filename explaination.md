# How inference works

We segment a GeoTIFF with **SAM 3** using a short text prompt per class. The result is a
mask with the same size, CRS and geotransform as the input.

## 1. Where each step runs

| Step | Machine | Code |
|---|---|---|
| Receive the upload and stream it to the server | Host PC | `app/api.py`, `app/remote_store.py` |
| Check the GeoTIFF and read its metadata | GPU server | `worker/cli.py`, `worker/metadata.py` |
| Queue the run | Host PC | `app/runner.py` |
| Send the job to the GPU server | Host PC | `app/gpu.py` |
| Tile, predict, stitch, write outputs | GPU server | `worker/pipeline.py` |
| Run SAM 3 | GPU server | `worker/sam3_client.py` |
| Stream results to the browser | Host PC | `app/api.py` |

```text
Browser -> Host                             GPU server (E: drive)
upload  ----- streamed (SFTP) ------------> inputs/<image>.tif, then checked
run     ----- job (JSON line) ------------> read TIFF -> tile -> SAM 3 -> stitch
        <---- progress (JSON) -------------
                                            runs/<run>/ mask, overlay, result
view    <---- streamed (SFTP) -------------
```

Images and results are stored only on the GPU server. The host keeps a small database.

One job runs at a time. The worker process stays alive between jobs, so the model loads
once, and it stops after 10 idle minutes. It talks to the host over the SSH session, so it
opens no network port.

## 2. The model

| Item | Value |
|---|---|
| Model | `facebook/sam3` (image model), pinned to one revision |
| Weights | `sam3.pt`, about 3.45 GB, stored on the GPU server |
| Input | 1008 × 1008 RGB |
| Precision | `bfloat16` autocast on CUDA |
| Training on our data | None. The pretrained model is used as it is |

## 3. Classes and prompts

All of this is set in `worker/config.py`.

| Class | Text prompts | Default confidence | Target resolution |
|---|---|---|---|
| building | `building` | 0.5 | 0.2 m/px |
| forest | `forest`, `tree` | 0.5 | 0.3 m/px |
| roads | `road` | 0.5 | 0.3 m/px |
| water | `water`, `river`, `lake` | 0.5 | 0.5 m/px |

These are starting values that have not been tuned against ground truth. The confidence
chosen in the UI replaces the default and applies to every prompt of the class.

## 4. Preparing the image

1. **Check it.** It must be a GeoTIFF with a CRS and at least 3 bands.
2. **Pick bands.** Bands 1, 2 and 3 are read as red, green and blue. Others are ignored.
3. **Find the ground resolution** (metres per pixel) from the geotransform. Feet are
   converted. Latitude/longitude images are converted approximately, using the latitude
   at the image centre.
4. **Convert to 8-bit** if needed. Each band is stretched between its 2nd and 98th
   percentiles. The limits are computed once from a downsampled copy of the whole image,
   so neighbouring tiles keep the same brightness. 8-bit images are not changed.

## 5. Resampling and tiling

SAM 3 always sees 1008 × 1008 pixels, so the resolution decides how much ground one tile
covers. Each class has a target resolution:

```text
scale  = target resolution / image resolution      (at least 0.5)
window = 1008 × scale                              source pixels read per tile
```

- **Finer imagery than the target** (scale above 1) is downsampled by averaging.
- **Coarser imagery** (scale below 1) is enlarged bilinearly, at most 2×. Enlarging adds
  no detail.

Neighbouring tiles overlap by 128 model pixels. Only the **centre** of each prediction is
kept (64 pixels are dropped on every side), so each output pixel comes from exactly one
tile. Tiles reaching past the image edge are padded with black. Tiles containing only
nodata are skipped. Jobs needing more than 20,000 tiles are rejected.

Example for a 3832 × 3808 image at about 0.366 m/px:

| Class | Source window | Approximate tiles |
|---|---|---|
| building | 551 px | 64 |
| forest, roads | 826 px | 36 |
| water | 1377 px | 16 |

## 6. Running SAM 3 on a tile

```python
processor.set_confidence_threshold(confidence)
state = processor.set_image(tile)          # image encoded once
for prompt in class_prompts:
    output = processor.set_text_prompt(prompt=prompt, state=state)
    mask |= output["masks"][:, 0].any(dim=0)
```

For each prompt, SAM 3 proposes objects. An object is kept when its score (object score ×
the model's score that the concept is present) is above the confidence threshold. Its
pixels are included where the mask probability is above 0.5.

All kept objects, from all prompts, are merged into **one yes/no mask**. Individual
objects and their scores are not saved.

## 7. Building the outputs

The tile mask is mapped back to source pixels (nearest neighbour) and written into place.

| File | Content |
|---|---|
| `mask.tif` | `uint8` GeoTIFF, tiled and compressed: `0` background, `1` class, `255` nodata |
| `overlay.png` | Preview with the class colour at 45% opacity, longest side up to 4096 px |
| `result.json` | Prompts, confidence, resolutions, tile count, detected pixels and area, time |

Detected area is `positive pixels × pixel width × pixel height`, in square metres.

## 8. What affects quality

| Symptom | Try |
|---|---|
| Objects missed | Lower the confidence, for example to 0.3 |
| Too many false detections | Raise the confidence |
| Small objects missed | Use a finer (smaller) target resolution |
| Large areas broken into pieces | Use a coarser (larger) target resolution |
| Wrong things detected | Change the prompt wording |
| Strange colours in the overlay | Check that bands 1–3 really are red, green and blue |

Restart the host app after changing `worker/config.py`.

## 9. Limitations

- Accuracy has not been measured against labelled data.
- Text prompts are likely to work less well for roads (thin networks) and forest
  (shapeless areas) than for distinct objects.
- Each tile is judged on its own, so objects larger than a tile's kept centre can show
  breaks along tile borders.
- Imagery much coarser than the target resolution gives weak results.
- The output is a raster mask only; there are no vector polygons.
