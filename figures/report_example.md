### Input JSON
```json
{
 "case_id": "case_0004",
 "segmentation": {
  "model": "MedSAM",
  "prompt": "bounding box"
 },
 "size": {
  "area_px": 2486,
  "equivalent_diameter_px": 56.3,
  "long_axis_px": 64.6,
  "short_axis_px": 49.5
 },
 "shape": {
  "descriptor": "oval",
  "ellipse_fit_iou": 0.919,
  "axis_ratio": 0.765
 },
 "orientation": {
  "descriptor": "parallel",
  "depth_to_width_ratio": 0.783
 },
 "margin": {
  "descriptor": "circumscribed",
  "solidity": 0.979,
  "convexity": 0.988
 },
 "echo_pattern": {
  "descriptor": "hypoechoic",
  "echo_ratio": 0.446,
  "heterogeneity": 0.202
 },
 "posterior_features": {
  "descriptor": "enhancement",
  "posterior_ratio": 1.487
 },
 "descriptor_reliability": {
  "shape": "moderate",
  "orientation": "high",
  "margin": "low",
  "echo_pattern": "high",
  "posterior_features": "high"
 },
 "units_note": "All sizes are in image pixels; no physical scale is available.",
 "reliability_note": "How often each automated descriptor matched the one measured on expert outlines (high: kappa >= 0.8, moderate: 0.6-0.8, low: < 0.6).",
 "features_version": "v1"
}
```

---

#### Automated lesion description: case_0004
*Outline: MedSAM (box prompt) · measurements: Python · text: qwen2.5:7b*

**Size.** The lesion has an area of 2486 pixels and an equivalent diameter of 56.3 pixels.
**Shape** *(oval)*. The shape descriptor is oval with an ellipse fit IoU of 0.919 and an axis ratio of 0.765.
**Orientation** *(parallel)*. The orientation descriptor is parallel with a depth to width ratio of 0.783.
**Margin** *(circumscribed)*. The margin descriptor is circumscribed with a solidity of 0.979 and a convexity of 0.988; the automated assessment is uncertain and should be confirmed by a radiologist.
**Echo pattern** *(hypoechoic)*. The echo pattern descriptor is hypoechoic with an echo ratio of 0.446 and a heterogeneity of 0.202.
**Posterior features** *(enhancement)*. The posterior features descriptor shows enhancement with a posterior ratio of 1.487.

**Impression.** The lesion is oval with a hypoechoic echo pattern and enhanced posterior features. The margin descriptor is uncertain and should be confirmed by a radiologist.

**Limitations.** Sizes are in image pixels (no physical scale). Descriptors are image-based proxies for the BI-RADS lexicon computed from an automated outline; the margin assessment has low agreement with expert outlines.

> ⚠️ Automated, research-only description generated from image measurements. Not a diagnosis.

---

#### Automated lesion description: case_0004
*Outline: MedSAM (box prompt) · measurements: Python · text: gemma3:4b*

**Size.** The lesion measures 2486 px in area, 56.3 px equivalent diameter, 64.6 px long axis and 49.5 px short axis.
**Shape** *(oval)*. The shape is oval with an ellipse fit IOU of 0.919 and an axis ratio of 0.765.
**Orientation** *(parallel)*. The orientation is parallel with a depth to width ratio of 0.783.
**Margin** *(circumscribed)*. The margin is circumscribed with a solidity of 0.979 and a convexity of 0.988.
**Echo pattern** *(hypoechoic)*. The echo pattern is hypoechoic with an echo ratio of 0.446 and heterogeneity of 0.202.
**Posterior features** *(enhancement)*. The posterior features show enhancement with a posterior ratio of 1.487.

**Impression.** A 2486 px oval lesion with a 56.3 px equivalent diameter is present. The lesion is hypoechoic with enhancement of posterior features.

**Limitations.** Sizes are in image pixels (no physical scale). Descriptors are image-based proxies for the BI-RADS lexicon computed from an automated outline; the margin assessment has low agreement with expert outlines.

> ⚠️ Automated, research-only description generated from image measurements. Not a diagnosis.

---

#### Automated lesion description: case_0004
*Outline: MedSAM (box prompt) · measurements: Python · text: gemini-3.8-flash*

**Size.** The lesion measures 64.6 px along the long axis and 49.5 px along the short axis, with an area of 2486 px and an equivalent diameter of 56.3 px.
**Shape** *(oval)*. The shape descriptor is oval, with an ellipse fit IoU of 0.919 and an axis ratio of 0.765.
**Orientation** *(parallel)*. The orientation descriptor is parallel, with a depth-to-width ratio of 0.783.
**Margin** *(circumscribed)*. The margin descriptor is circumscribed with a solidity of 0.979 and convexity of 0.988, but the automated assessment is uncertain and should be confirmed by a radiologist.
**Echo pattern** *(hypoechoic)*. The echo pattern descriptor is hypoechoic, with an echo ratio of 0.446 and heterogeneity of 0.202.
**Posterior features** *(enhancement)*. The posterior features descriptor is enhancement, with a posterior ratio of 1.487.

**Impression.** The lesion presents as an oval, parallel, circumscribed, and hypoechoic finding with posterior enhancement.

**Limitations.** Sizes are in image pixels (no physical scale). Descriptors are image-based proxies for the BI-RADS lexicon computed from an automated outline; the margin assessment has low agreement with expert outlines.

> ⚠️ Automated, research-only description generated from image measurements. Not a diagnosis.