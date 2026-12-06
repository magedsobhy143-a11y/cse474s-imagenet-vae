# Latent Space Analysis — Notes

## 1. t-SNE map (latent_tsne_val.png)
The 10 classes do not form separate clusters; points of different
classes are mixed together across the plot. This suggests the VAE's
latent space organises images by low-level visual properties (colour,
background, overall brightness/contrast) rather than by semantic class,
since the VAE was trained only to reconstruct images, with no label
information. This is an honest negative finding, consistent with the
project's expectation that unsupervised representations may not
separate classes well.

(Section continues after dims/traversals/interpolation/overlap numbers.)

## 2. Traversals (dims 71, 20, 254 — the 3 most active)
- Dim 71: controls overall colour tone, from cool/pale (-3) to warm/orange (+3).
- Dim 20: controls the size/darkness of the central dark silhouette, which grows larger and darker from -3 to +3.
- Dim 254: controls overall brightness and sharpness, from dark/blurry (-3) to bright/warm and more defined (+3).

All three dimensions affect global visual properties (colour, brightness,
silhouette size) rather than class-specific details, consistent with the
mixed t-SNE map above.

## 3. Interpolation (Boston bull → miniature schnauzer)
The decoded images barely change in shape across the whole path from
t=0 to t=1; only colour/sharpness shift slightly. This shows the two
classes sit very close together in latent space, confirming the overlap
already suggested by the mixed t-SNE map.

## 4. Class overlap (quantified)
Centroid distances alone do not predict confusion well: the smallest
centroid distance (garter snake vs miniature schnauzer) is not the most
confused pair. Instead, the nearest-neighbour search shows garter snake
and kit fox are confused most often (81 total confusions between them,
out of 1300 VAL images), despite a mid-range centroid distance.

Example images (overlap_examples.png) show why: both classes are
photographed in similar earthy, natural outdoor settings (brown soil,
green grass, rocks), with similar colour palettes and lighting, even
though they are biologically unrelated. This confirms the pattern seen
throughout this analysis: the VAE's latent space groups images by
low-level visual statistics (colour, texture, background), not by
semantic class identity, because it was trained only to reconstruct
pixels with no label supervision.

## Summary
All four analyses (t-SNE map, traversals, interpolation, and the
overlap numbers) point to the same honest conclusion: this VAE's
latent space captures general visual appearance well, but does not
cleanly separate the ten ImageNet classes. This is expected for a
purely unsupervised model and is reported here as-is, per the project
brief's acceptance of honest negative findings.
