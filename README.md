<div align="center">

# FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning

Xiyuan Yang<sup>1†</sup>, Lingjie Chen<sup>1†</sup>, Pinxin Liu<sup>2†</sup>, Shentao Yang<sup>3</sup>, Tianxin Wei<sup>4</sup>, Xuying Ning<sup>1</sup>, Yuejia Li<sup>5</sup>, Jing Lyu<sup>6</sup>, Jianshu Zhang<sup>7</sup>, Bingxuan Li<sup>1</sup>, Rui Pan<sup>1</sup>, Hanghang Tong<sup>1*</sup>, Jingrui He<sup>1*</sup>, Zhenyu Liao<sup>6*</sup>

<sup>1</sup>University of Illinois Urbana-Champaign &nbsp; <sup>2</sup>University of Rochester &nbsp; <sup>3</sup>The University of Texas at Austin &nbsp; <sup>4</sup>Meta &nbsp; <sup>5</sup>UC Berkeley &nbsp; <sup>6</sup>Independent Researcher &nbsp; <sup>7</sup>Northwestern University

<sup>†</sup>Equal contribution &nbsp; <sup>*</sup>Corresponding authors. Contact: xiyuany4@illinois.edu, lingjie7@illinois.edu, liaozhenyu2004@gmail.com

[![Project page](https://img.shields.io/badge/Project-page-ff5a1f?style=flat-square)](https://xiyuanyang45.github.io/FlashRobo/)
[![Code](https://img.shields.io/badge/Code-FlashRobo-24292f?style=flat-square&logo=github&logoColor=white)](https://github.com/xiyuanyang45/FlashRobo)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-FlashRobo--27B-ffb000?style=flat-square)](https://huggingface.co/DCTR/FlashRobo-27B)

**A 27B vision-language model that reasons in plain language before every move, at 1.0–1.8 decisions per second.**

</div>

---

Open VLMs trained with RL already work as robot policies on LIBERO, LIBERO-Pro, RoboDojo and RoboLab, but they think
for over 3,200 tokens before each move: more than 4 s per action, even on a GB300. FlashRobo makes the same kind of
policy reason in near real time with three components:

| | Component | What it changes | Effect |
|---|---|---|---|
| ① | Efficient-reasoning post-training | fewer tokens per decision | 0.58× tokens, +4.4 pp success on average |
| ② | Multi-token prediction (our drafter) | longer acceptance length | acceptance length 4.06 (3.2 off the shelf; all measured by us), 3.5× faster decoding |
| ③ | Deployment optimization (TP2 megakernel) | less time per step | 1,000+ TPS per request on 2× B300, 1.7× faster than SGLang on average |

End to end, thinking time per LIBERO decision drops from 4.3 s (PEAR-27B as published) to 1.3 s.

## Models

| Model | Description |
|---|---|
| [DCTR/FlashRobo-27B](https://huggingface.co/DCTR/FlashRobo-27B) | the post-trained policy (BF16) |
| [DCTR/FlashRobo-27B-NVFP4](https://huggingface.co/DCTR/FlashRobo-27B-NVFP4) | NVFP4 checkpoint, for deployment |
| [DCTR/FlashRobo-27B-DFlash2](https://huggingface.co/DCTR/FlashRobo-27B-DFlash2) | the drafter for multi-token prediction |

## Repository layout

```
1_post_training/            ① efficient-reasoning RL post-training (coming soon)
2_multi_token_prediction/   ② drafter weights and fine-tuning (coming soon)
3_deployment/               ③ single-GPU and TP2 megakernel (coming soon)
docs/                       project page (GitHub Pages, served from main /docs)
  index.html       the article
  appendix.html    full 64k / 128k / 256k results
  assets/          charts, demo player, recorded demo episodes
```


## Notes

All results are in simulation. Timing comes from replaying recorded episodes at measured decoding speeds on 2× B300.

## Citation

```bibtex
@misc{yang2026flashrobo,
  title        = {FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning},
  author       = {Yang, Xiyuan and Chen, Lingjie and Liu, Pinxin and Yang, Shentao and Wei, Tianxin and
                  Ning, Xuying and Li, Yuejia and Lyu, Jing and Zhang, Jianshu and Li, Bingxuan and Pan, Rui and Tong, Hanghang and He, Jingrui and Liao, Zhenyu},
  year         = {2026},
  howpublished = {\url{https://xiyuanyang45.github.io/FlashRobo/}},
  note         = {Code: https://github.com/xiyuanyang45/FlashRobo}
}
```
