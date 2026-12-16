# PRISMA: Perceptually Robust Iterative Similarity Momentum Attack

Code, data split and experiment scripts for the revised version of the paper "Perceptually Robust Iterative Similarity Momentum Attack" (Engineering Applications of Artificial Intelligence, manuscript EAAI-24-14283).

PRISMA protects face images against face recognition (FR) models trained on them. Stage 1 trains a surrogate classifier on the images to be protected and, for each identity, takes as target the mean pooled feature of the classes the surrogate most often confuses with it. Stage 2 moves every image of the identity toward that target with a momentum-based iterative gradient method and stops each image when its PSNR-HVS-M against the original would fall below a threshold (37.5 dB in the paper).

## Repository layout

- `prisma_rerun/`: PRISMA (Stage 1 target computation and Stage 2 protection in `protect.py`), victim training and evaluation, the baselines, and the scripts of every experiment in the paper (main comparison, seeds, embedding-based recognizers, minors, leakage, reverse attacks, compression, adversarial training, perceptual quality, thresholds, ablation, runtime, parameters).
- `prisma_rerun/lowkey_env/`: environment used to run the official LowKey attack code (grid sampling with `align_corners=True`, the convention of LowKey's alignment transform). LowKey's code itself is not included; it is available as supplementary material at https://openreview.net/forum?id=hJmtwocEqzc.
- `fawkes_package/`: the Fawkes 1.0.3 package as run for the baselines. Its feature-extractor weights (`model/*.h5`) are downloaded by Fawkes and are not included.
- `splits/`: the exact split (`train_files.txt`, `val_files.txt`, `probes_files.txt`), the list of the 53 minors (`minors.txt`), file counts (`counts.json`), SHA-256 hashes of every original image, and the probes that are byte-identical to a training or validation image (`duplicated_probes.txt`).
- `env/`: software and hardware of the runs (Python 3.14, PyTorch 2.11.0, torchvision 0.26.0, CUDA 12.8; Fawkes under TensorFlow 2.9.3).
- `COMMANDS.txt`: the exact arguments of every run, as recorded by the runs themselves.
- `submitted_version/`: the notebooks of the originally submitted version, kept for reference. The revised paper uses the code above.

## Data

- MTF dataset (5,246 images of 240 identities): https://sobigdata.d4science.org/catalogue-sobigdata?path=/dataset/multi-task_faces_mtf_dataset
- Minors' images (417 images of 53 underage public figures): https://drive.google.com/drive/folders/1FaUx_nDxKmz_baxsC5C7pTT8_w2sGNI0?usp=sharing

Together they give 3,973 training, 385 validation and 1,305 probe images of 293 identities, as listed in `splits/`.

## Running

Scripts use absolute paths of the machine they were run on (`/home/younas/PRISMA/...`); set the data and output paths at the top of each script before running. The arguments of every run in the paper are in `COMMANDS.txt`, and `protect.py --help` lists PRISMA's options (defaults in the paper: alpha = 2/255, epsilon = 8/255, mu = 1, Gaussian kernel 5 with sigma = 1.5, at most 1,000 updates, `--stop psnrhvsm --hvsm-thr 37.5`).
