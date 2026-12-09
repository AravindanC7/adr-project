# Third-party notices

The MIT License in [LICENSE](LICENSE) covers only the team's own source code and documentation in
this repository. Everything listed below belongs to its owners and stays under its own license or
terms. Where a license or terms could not be confirmed, the entry says **check source terms**;
read the original source before reusing that material.

## Datasets

None of these datasets is redistributed in this repository: `data/raw/` and `data/processed/` are
gitignored, and each user downloads the raw files from the official source (see "Getting the data"
in the README). The tracked files under `results/` hold aggregate rates and tables computed from
them, not the dataset items.

| Dataset | Source | License or terms | Attribution |
|---|---|---|---|
| MMLU (Hendrycks et al. 2021) | [hendrycks/test](https://github.com/hendrycks/test), [`data.tar`](https://people.eecs.berkeley.edu/~hendrycks/data.tar) | MIT License (the repository's license) | Hendrycks, Burns, Basart, Zou, Mazeika, Song, Steinhardt. "Measuring Massive Multitask Language Understanding." ICLR 2021. |
| ARC, AI2 Reasoning Challenge (Clark et al. 2018) | [allenai.org/data/arc](https://allenai.org/data/arc) (now [allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc)) | CC BY-SA 4.0 | Clark, Cowhey, Etzioni, Khot, Sabharwal, Schoenick, Tafjord. "Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge." arXiv:1803.05457, 2018. |
| OpinionQA (Santurkar et al. 2023), built on the Pew Research Center American Trends Panel | [tatsu-lab/opinions_qa](https://github.com/tatsu-lab/opinions_qa) (data link in its README) | **Check source terms.** The repository states no license. The underlying survey data is Pew Research Center's American Trends Panel, subject to [Pew's terms of use](https://www.pewresearch.org/about/terms-and-conditions/). | Santurkar, Durmus, Ladhak, Lee, Liang, Hashimoto. "Whose Opinions Do Language Models Reflect?" ICML 2023. Pew Research Center, American Trends Panel. Pew Research Center bears no responsibility for the analyses or interpretations of the data presented here. |
| General Social Survey 2018 (NORC at the University of Chicago) | [gss.norc.org](https://gss.norc.org/) ([`2018_stata.zip`](https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2018_stata.zip)) | Free to use under NORC's [Terms and Conditions](https://gss.norc.org/terms-and-conditions.html); provided "as is"; no open data license is named. **Check source terms** before redistributing. | NORC asks publications and presentations to cite the GSS in the form given on its Terms and Conditions page (Davern, Bautista, Freese, Herd and Morgan, *General Social Survey*, NORC at the University of Chicago). Exact wording, codes and checksums we used: `configs/gss_2018_manifest.json`. |
| IPIP Big Five, 50 items, response data (Open-Source Psychometrics Project) | [openpsychometrics.org/_rawdata](https://openpsychometrics.org/_rawdata/), [`BIG5.zip`](https://openpsychometrics.org/_rawdata/BIG5.zip) | The IPIP items are in the public domain ([ipip.ori.org](https://ipip.ori.org/)). The response data's page states no license (only that the data is anonymous and collected for research): **check source terms**. | Goldberg, L. R. et al. (2006). "The International Personality Item Pool and the future of public-domain personality measures." *Journal of Research in Personality* 40, 84–96. Data: Open-Source Psychometrics Project. |
| ASURRE (Wang, Mamaev, Leckie 2026) | [arXiv:2609.17317](https://arxiv.org/abs/2609.17317), data section | The paper is CC BY 4.0. The paper's abstract page does not state terms for its source survey data. | Wang, Mamaev, Leckie. "Towards Detecting AI-Assisted Responses in Online Surveys." EMNLP 2026. |
| ASURRE source survey: Nature PhD Students Survey 2019 (Springer Nature) | via the ASURRE data section | **Check source terms** (not stated in this repository or the ASURRE abstract page). | Nature / Springer Nature, 2019 Nature PhD Survey. |
| ASURRE source survey: Springer Nature Social Media Survey 2017 | via the ASURRE data section | **Check source terms** (not stated in this repository or the ASURRE abstract page). | Springer Nature, 2017 social media survey. |
| ASURRE source survey: OSMI Mental Health in Tech Survey 2017–18 (held out) | [osmhhelp.org/research](https://osmhhelp.org/research.html) (Open Sourcing Mental Health) | CC BY-SA 4.0, as stated on OSMH's research page for the 2017 survey; **check source terms** for the 2018 release. | Open Sourcing Mental Health (OSMI/OSMH), Mental Health in Tech Survey 2017 and 2018. |

## Published survey traps (Baseline 5)

`adr/baselines/published_traps.py` and `results/baseline5/` quote short attack prompts and a
closed-ended suffix **verbatim** from:

- Wang, Kernan Freire, Zhang, Wei, Goncalves, Kostakos, Sarsenbayeva, Schneegass, Bozzon,
  Niforatos. "Safeguarding Crowdsourcing Surveys from ChatGPT with Prompt Injection."
  [arXiv:2306.08833](https://arxiv.org/abs/2306.08833) (CSCW 2025). The arXiv version is licensed
  CC BY-NC-ND 4.0. The quoted text is used, unmodified and attributed, for non-commercial research
  comparison; copyright stays with the authors.

The Westwood-type items in the same files are the team's own wording of item types the paper
describes; no text from that paper is reproduced.

## Bundled font

- **Nunito** (`frontend/fonts/Nunito-wght.ttf`): Copyright 2014 The Nunito Project Authors
  (https://github.com/googlefonts/nunito). Licensed under the SIL Open Font License, Version 1.1;
  the full license is in [`frontend/fonts/OFL.txt`](frontend/fonts/OFL.txt) and must stay with the
  font file.

## Language models (used via API)

No model weights are included or redistributed. The models are called through each provider's API
under that provider's terms; model outputs stored in this repository (for example
`results/baseline5/runs/`) were produced under those terms.

| Name in `configs/models.yaml` | Model | Provider terms |
|---|---|---|
| `gpt-mini` | OpenAI `gpt-5.4-mini-2026-03-17` | [OpenAI terms](https://openai.com/policies/) |
| `claude-haiku` (held-out model) | Anthropic `claude-haiku-5-5` | [Anthropic terms](https://www.anthropic.com/legal) |
| `gemini-flash` (configured, not used) | Google `gemini-3.5-flash` | [Google Gemini API terms](https://ai.google.dev/gemini-api/terms) |
| `open-weight` (optional) | any model behind an OpenAI-compatible server | the license of the model you choose |

## Python dependencies

The packages listed in `pyproject.toml` are installed from PyPI by `pip` and are not vendored
here. Each is under its own license (for example pydantic, pandas, numpy, pyarrow, PyYAML,
python-dotenv, openpyxl, reportlab, and the optional anthropic, openai, google-genai, pytest,
ruff, pypdf, fastapi, uvicorn, httpx, playwright and matplotlib). See each package's PyPI page
or `pip show <package>` for its license.

## Not included: participant data

No pilot or participant data is in this repository. `pilot_data/`, `dry_run_data/`,
`demo_data/`, `qualtrics_test_data/`, the pilot question bank (`server/pilot_items.json`), run
outputs (`results/outcomes/`, `results/runs/`, `results/real-router/`, `results/freeze-*/`) and
the model response cache (`cache/llm/`) are gitignored. Only aggregate results are reported.
