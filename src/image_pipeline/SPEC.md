# Project: Do face enhancers make real faces look fake to deepfake detectors?

Data: Kaggle "140k Real and Fake Faces", ~1500 real + ~1500 fake, split by source image (all versions of one face stay in the same split).
Classes: REAL (real, degraded), ENHANCED-REAL (real, GFPGAN-enhanced), FAKE (fake, degraded or enhanced, equal mix).
Degrade: blur + downscale + JPEG. Enhance: GFPGAN.
Models (same backbone, splits, epochs): A = X only, B = enhance(X) only, C = both.
Metrics: false-positive rate on ENHANCED-REAL, accuracy, F1, AUC.
Explainability: Grad-CAM, stream importance by zeroing features.
Modules, built one at a time: 1 data prep, 2 features + sklearn (Plan B), 3 fine-tuning, 4 evaluation, 5 web app.
Rules: test every script on 20 images first. Save outputs to /outputs. No made-up numbers.