# Reference-image analysis

Analyze the actual pixels of every supplied image with a vision-capable model before writing H3 prompts. Do not infer content from filenames.

## Required output

Produce one entry per image in the same order as `reference_images`:

```json
{
  "source": "characters/example.png",
  "observed_subjects": [
    {
      "role": "stable neutral label",
      "visible_appearance": "face shape, visible complexion, build, and distinctive marks without guessing identity",
      "hair": "color, length, style, ornaments",
      "costume": {
        "silhouette": "overall cut and proportions",
        "upper": "neckline, bodice, collar, shoulder structure",
        "sleeves": "length, shape, transparency, layers",
        "waist": "belt, corset, sash, armor, ornaments",
        "lower": "skirt, trousers, robe layers, slit, train",
        "materials": "visible fabric, metal, leather, translucency",
        "colors_patterns": "main colors, embroidery, filigree, motifs",
        "accessories": "crown, jewelry, armor, props, footwear"
      }
    }
  ],
  "background": "architecture, furniture, landscape, lighting, time of day",
  "composition": "aspect ratio, framing, pose, camera angle, subject placement",
  "visual_style": "photorealistic, animation, illustration, xianxia, cinematic treatment, palette",
  "uncertainties": ["details that are occluded, ambiguous, or too small to verify"],
  "preserve_exactly": ["specific visible identity, costume, accessory, background, and style attributes"],
  "avoid_drift": ["plausible but incorrect redesigns suggested by the requested scene or generic genre words"]
}
```

## Prompt conversion

Convert each image's subject entry into one precise English `reference_subjects` string. Include the visible face, hair, garment structure, colors, materials, patterns, ornaments, and props. Say `exact ... shown in <Picture N>` and `do not redesign` for essential costume elements.

Move shared environment and visual-style observations into `defaults.base_prompt`. Add explicit exclusions only for drift risks supported by the image analysis or the user's stated intent. For example, if the user identifies a Chinese xianxia reference, preserve that provenance and exclude unrelated Western medieval or other costume redesigns. Do not guess cultural provenance from appearance alone.

If a detail is hidden or ambiguous, mark it as uncertain instead of inventing it. If the target frame changes portrait references into a wide multi-character composition, recommend generating a composition-correct first frame before video generation.
