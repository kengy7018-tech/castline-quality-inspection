# Model report: casting quality inspection

## 1. Summary
A MobileNetV2 network, pretrained on ImageNet and fine-tuned on 910 photos of cast pump impellers, sorts parts into **acceptable** or **defective**. On 195 held-out photos it made 0 false alarms and 0 missed defects. This is a single small test set from one camera setup, so read it as an upper bound. The data contains a background shortcut (section 7) that must be fixed before production use.

## 2. Data
Source: "Casting product image data for quality inspection", Ravirajsinh Dabhi, Kaggle (CC BY-NC-ND 4.0). We use the 1300 original 512x512 photos (519 good, 781 defective), converted to grey and resized to 224x224. The augmented 300x300 copy shipped with the dataset is not used, because augmented twins of one photo can land in both train and test.

| Split | Good | Defective |
|---|---|---|
| train | 363 | 547 |
| val | 78 | 117 |
| test | 78 | 117 |

## 3. Leakage controls
- Exact duplicates (MD5): 0.
- Near-identical burst shots are linked (thumbnail correlation >= 0.98) and each group is kept in one split: 82 photos sit in multi-photo groups; 0 groups mix labels. Highest cross-split similarity: 0.9799.
- A plain random split would have given 5 of 195 test photos a near-twin in training.
- Split before augmentation; only training photos are augmented.
- Head regularisation, epoch and threshold are chosen on validation only. Test is used for reporting.
- Sensitivity: accuracy on the 43 test photos with similarity below 0.90 to every training photo is 100.0%.
- Limit: the source publishes no part, batch or session ID, so two different shots of one physical part cannot be ruled out across splits.

## 4. Preprocessing, augmentation and training
- Input: grey repeated to 3 channels, per-channel mean subtraction, scale 0.017.
- Augmentation (7 extra views per training photo): horizontal flip, rotation 0-360 degrees, scale 0.92-1.08, shift 4%, contrast 0.8-1.2, brightness +/-30, Gaussian blur, Gaussian noise.
- Stage 1: frozen backbone, L2 logistic head (class balanced).
- Stage 2: fine-tune the last inverted-residual block, the 1280-channel convolution and the head. Adam, cosine schedule, dropout 0.2, weight decay, class-weighted cross-entropy. BatchNorm is folded into the convolutions. Best epoch 7 of 8.
- Implementation: PyTorch was not available, so the frozen trunk runs in ONNX Runtime and the trainable tail has NumPy forward and backward passes, checked against numerical gradients.

![Fine-tuning history](figures/history.png)

## 5. Results
Operating threshold 0.23, chosen on validation by minimising 10 x missed defects + false alarms.

| Metric | Test | 95% Wilson interval |
|---|---|---|
| Accuracy | 100.0% | 98.1% to 100.0% |
| Recall | 100.0% | 96.8% to 100.0% |
| Specificity | 100.0% | 95.3% to 100.0% |
| Precision | 100.0% |  |
| F1 | 100.0% |  |
| ROC AUC | 1.0000 |  |

Validation: accuracy 100.0%, recall 100.0%, 0 false alarms, 0 missed.

| Model (threshold from validation) | Accuracy | ROC AUC | False alarms | Missed |
|---|---|---|---|---|
| Background corners only (shortcut probe) | 60.0% | 0.854 | 78 | 0 |
| 24x24 pixels + logistic regression | 62.6% | 0.903 | 73 | 0 |
| MobileNetV2 frozen + linear head | 99.0% | 1.000 | 2 | 0 |
| MobileNetV2 fine-tuned (deployed) | 100.0% | 1.000 | 0 | 0 |

Fine-tuning and the frozen backbone differ by only a couple of test photos, too few to be statistically meaningful.

Review band: scores from 0.2 to 0.8 go to a human (1 of 195 test photos).

![Test curves](figures/test_curves.png)

## 6. Misclassification analysis
The deployed model made no errors on clean test photos, and none on validation at this threshold, so errors are studied on the frozen-backbone model and under simulated factory conditions (27 example cases are browsable in the app's Error lab).

![Errors](figures/errors.png)

| Stress on test photos | Accuracy | Recall | False alarms | Missed |
|---|---|---|---|---|
| clean | 100.0% | 100.0% | 0 | 0 |
| rotate 37° | 100.0% | 100.0% | 0 | 0 |
| brightness +50 | 99.0% | 100.0% | 2 | 0 |
| brightness -50 | 94.9% | 100.0% | 10 | 0 |
| low contrast x0.5 | 97.4% | 97.4% | 2 | 3 |
| blur σ=1.5 | 95.9% | 99.1% | 7 | 1 |
| blur σ=3 | 89.7% | 97.4% | 17 | 3 |
| noise σ=15 | 93.8% | 96.6% | 8 | 4 |
| half resolution | 99.5% | 100.0% | 1 | 0 |
| shift 12% | 98.5% | 100.0% | 3 | 0 |
| background flattened | 96.4% | 99.1% | 6 | 1 |

![Robustness](figures/robustness.png)

Findings:
- **Missed defects** (the costly error) come from low contrast, blur and noise, which erase small nicks and pinholes.
- **False alarms** rise sharply when good parts are dimmed. Dim photos resemble the darker backdrop common among defective parts.
- **Class activation maps** are 7x7 and sometimes light up on background. They are a hint, not a defect locator.

## 7. Background shortcut
Using only the four image corners, which contain no part, a linear model reaches ROC AUC 0.854. Median corner grey in training: good 204, defective 160. Replacing the background with flat grey lowers test accuracy to 96.4%. So the network mostly reads the part, but not only the part. Both slices (darker and lighter background) score 100.0% and 100.0%, but the darker slice has only 9 good parts.

## 8. Deployment
**Serving.** ONNX model (`models/casting_qc.onnx`), REST API (`api/server.py`), CLI (`python -m qc.infer`) and an in-browser demo. Median latency 9 ms (p95 10 ms) per 224x224 image on a 2-core server CPU, excluding image capture and decoding.

**Guard.** Images unlike any training photo are sent to review. It rejected noise, a gradient, a checkerboard and a cat photo, and flagged 0 test parts. It does not detect subtle drift or a new kind of defect.

**Limitations**
- One product, one top view, one camera and lighting setup.
- Binary output; no defect type, size or location. 224x224 input can lose tiny defects.
- Sensitive to exposure, focus and noise (section 6); background shortcut (section 7).
- Test set is small: true recall could be as low as 96.8% even with no observed miss.
- The API has no authentication or TLS; put it behind a gateway.
- Dataset licence is non-commercial. A commercial system needs its own data.

**Before production**
1. Fix a neutral backdrop and controlled lighting; calibrate exposure daily.
2. Collect new images from the real line, including every defect type, with part IDs; split by part and date.
3. Run in shadow mode next to inspectors; agree a minimum recall and measure it on several hundred new defects.
4. Keep a manual route for review cases and for camera or model failure.
5. Log images and scores; monitor reject rate and brightness; re-validate after any change to product, tool or camera; version models for rollback.
