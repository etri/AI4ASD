# A Unified Approach to Stereotyped Behavior Detection for Screening Autism Spectrum Disorder - Official-Pytorch-Implementation

<img src="fig_architecture.png" width="1000">


This repository provides the official PyTorch implementation of the following **[paper](https://www.sciencedirect.com/science/article/pii/S0167865524002897)**


> A Unified Approach to Stereotyped Behavior Detection for Screening Autism Spectrum Disorder
>
> Cheol-Hwan Yoo, Jang-Hee Yoo, Moon-Ki Back, Woo-Jin Wang, Yong-Goo Shin*
>
> Pattern Recognition Letters 2024 
>
>
> Abstract: We propose a unified pipeline for the task of stereotyped behaviors detection for early diagnosis of Autism Spectrum Disorder (ASD). Current methods for analyzing autism-related behaviors of ASD children primarily focus on action classification tasks utilizing pre-trimmed video segments, limiting their real-world applicability. To overcome these challenges, we develop a two-stage network for detecting stereotyped behaviors: one for temporally localizing repetitive actions and another for classifying behavioral types. Specifically, building on the observation that stereotyped behaviors commonly manifest in various repetitive forms, our method proposes an approach to localize video segments where arbitrary repetitive behaviors are observed. Subsequently, we classify the detailed types of behaviors within these localized segments, identifying actions such as arm flapping, head banging, and spinning. Extensive experimental results on SSBD and ESBD datasets demonstrate that our proposed pipeline surpasses existing baseline methods, achieving a classification accuracy of 88.3% and 88.6%, respectively.

---

## Updates
22/04/2024: Project page built
>
15/11/2024: Project v1.2 update
>
04/12/2026: Reproducibility fixes. The classifier data loader used only 1 of the 64 sampled frames (the rest were zeros); this affected training and evaluation with `main_classifier.py` and is now fixed. Added an evaluation-only mode to `main_classifier.py`, set the `demo.py` defaults to the setting used in the paper (64 input frames, median filter size 9), and documented the evaluation protocol and the evaluated videos (see [Test](#test)).

All code and datasets related to this work will be made available. 

## Get Started
- Clone this repo and install dependencies:
```bash
install  Python>=3.8 environment with PyTorch>=1.8
git clone this repository
cd pbr4RRB
pip install -r requirements.txt
```

## Training
- Firstly, download video file (SSBD, ESBD, Countix, ...).
- To download and parse datasets, run the command below:
```python
python data/download_video_from_URL_SSBD_ESBD.py
python data/parse_SSBD_dataset.py
python data/parse_ESBD_dataset.py
python data/download_video_from_URL_countix.py
python data/parse_counitx_dataset.py
```

- Set `file_dir` at the top of each parse script to your data folder. The video file names must match the annotation files:
  - SSBD: `<DATA_ROOT>/SSBD/Dataset_revised_ych/<Class>/v_<Class>_NN.mp4`, where `<url>` in `data/Annotations_revised_SSBD/v_<Class>_NN.xml` gives the YouTube video.
  - ESBD: `<DATA_ROOT>/ESBD/Dataset/<Class>/watch_v=<id>.mp4`, matching `data/Annotation_revised_ESBD/<Class>/watch_v=<id>.xml`.
  - The download scripts use `pytube`. If it fails, download the videos with another tool and name them as above.
- The parse scripts create the per-frame ground truth (`<Class>_per_frame_periodicity_colorful/*.npy`) and the trimmed segments of each behavior (`<Class>_parsed/*.mp4`).

- To train code, run the command below:
```python
python main_classifier.py --train_DB ESBD --test_DB SSBD --data_root <DATA_ROOT> --model_name <NAME>
python main_repdetector.py
```

## Test

`<DATA_ROOT>` is the folder that contains `SSBD/` and `ESBD/`.

**1. Segment-level classification (the accuracies reported in the paper).**
The classifier trained on one dataset is evaluated on all annotated segments (`<Class>_parsed`) of the other dataset, with 64 input frames.
```python
python main_classifier.py --eval_only --train_DB ESBD --test_DB SSBD --checkpoint checkpoints/RRB_RA_Net_tr_ESBD_parsing.checkpoint --model_name eval_SSBD --data_root <DATA_ROOT>
python main_classifier.py --eval_only --train_DB SSBD --test_DB ESBD --checkpoint checkpoints/RRB_RA_Net_tr_SSBD_parsing.checkpoint --model_name eval_ESBD --data_root <DATA_ROOT>
```
Expected accuracy: 88.3% on SSBD (182/206 segments) and 88.6% on ESBD (365/412 segments).

**2. End-to-end detection and classification on untrimmed videos.**
```python
python demo.py --data_choice SSBD --data_root <DATA_ROOT> --visualize_result False
python demo.py --data_choice ESBD --data_root <DATA_ROOT> --visualize_result False
```
`demo.py` runs the full pipeline (repetition detection, then classification of the detected segments) and reports a different metric from 1: video-level classification accuracy and per-frame repetition detection scores. With the default settings, the video-level accuracy on our copies of the videos is 79.7% on SSBD (59 videos) and 90.8% on ESBD (87 videos). A few videos with low-confidence predictions can change between software environments. Use `--visualize_result True` to display the results (requires a display).

**Evaluated videos.** SSBD and ESBD are distributed as YouTube links, and some videos are no longer available, so your set of videos may differ from ours. The videos we evaluated are listed in `data/eval_videos_SSBD.txt` and `data/eval_videos_ESBD.txt`. `demo.py` evaluates only the videos that have a ground-truth file.


## Model

We provide our pre-trained models. 
You can test our network by putting pre-trained models on checkpoints folder.
- RRB_LA_Net_tr_countix.checkpoint : Repetition detector trained on Counitx.
https://drive.google.com/file/d/17KD7lQ5xm9lV9zsAqtL0sz9UO4aynJ7m/view?usp=drive_link
- RRB_RA_Net_tr_ESBD_parsing.checkpoint : Action classifier (VST) trained on parsed ESBD.
https://drive.google.com/file/d/1scUBv1v3HSenmo4ix4LKNfVMyOJQpVP8/view?usp=drive_link
- RRB_RA_Net_tr_SSBD_parsing.checkpoint : Action classifier (VST) trained on parsed SSBD.
https://drive.google.com/file/d/19Vamf353wwHyerQPjOkQbJhRqX7YObhs/view?usp=drive_link



## Experimental Results

Examples of result images on the *SSBD* and *ESBD* dataset. 
The green and red colors denote whether a frame belongs to a repetitive segment or not, respectively.

<img src="fig_result.png" width="1000">



## LICENSE
Please see [LICENSE.md](../LICENSE.md).

## Citation
If you make use of our work, please cite our paper.
```bibtex
@article{yoo2024unified,
  title={A unified framework to stereotyped behavior detection for screening Autism Spectrum Disorder},
  author={Yoo, Cheol-Hwan and Yoo, Jang-Hee and Back, Moon-Ki and Wang, Woo-Jin and Shin, Yong-Goo},
  journal={Pattern Recognition Letters},
  volume={186},
  pages={156--163},
  year={2024},
  publisher={Elsevier}
}
```
## Contact
If you have any question or comment, please email <ch.yoo@etri.re.kr>.
