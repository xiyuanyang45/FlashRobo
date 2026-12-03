<div align="center">

# FlashRobo

### Your VLM is a Robot Policy via Real-Time Reasoning

[![Project page](https://img.shields.io/badge/Project-page-ff5a1f?style=flat-square)](https://xiyuanyang45.github.io/FlashRobo/)
[![Code](https://img.shields.io/badge/Code-FlashRobo-24292f?style=flat-square&logo=github&logoColor=white)](https://github.com/xiyuanyang45/FlashRobo)

**A 27B vision-language model that reasons in plain language before every move, at 1.0–1.8 decisions per second.**

</div>

---

Open VLMs trained with RL already work as robot policies on LIBERO, LIBERO-Pro, RoboDojo and RoboLab, but they think
for over 3,200 tokens before each move: more than 4 s per action, even on a GB300. FlashRobo makes the same kind of
policy reason in near real time with three components:

| | Component | What it changes | Effect |
|---|---|---|---|
| ① | Efficient-reasoning post-training | fewer tokens per decision | ~0.6× tokens, +4.4 points success on average |
| ② | Speculative decoding (our drafter) | more tokens per step | 4.06 accepted tokens per step, 3.5× faster decoding |
| ③ | Deployment optimization (TP2 megakernel) | less time per step | 1,000+ TPS per request on 2× B300, 1.9× faster than SGLang |

End to end, thinking time per LIBERO decision drops from 4.3 s (PEAR-27B as published) to 1.3 s.

## Repository layout

```
post_training/         ① efficient-reasoning RL post-training (coming soon)
speculative_decoding/  ② drafter weights and fine-tuning (coming soon)
deployment/            ③ single-GPU and TP2 megakernel (coming soon)
docs/              project page (GitHub Pages, served from main /docs)
  index.html       the article
  appendix.html    full 64k / 128k / 256k results
  assets/          charts, demo player, recorded demo episodes
```


## Notes

All results are in simulation. Timing comes from replaying recorded episodes at measured decoding speeds on 2× B300.

## Citation

```bibtex
@misc{flashrobo2026,
  title        = {FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning},
  author       = {FlashRobo Team},
  year         = {2026},
  howpublished = {\url{https://xiyuanyang45.github.io/FlashRobo/}},
  note         = {Code: https://github.com/xiyuanyang45/FlashRobo}
}
```
