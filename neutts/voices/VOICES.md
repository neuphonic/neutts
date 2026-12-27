# Stock voices

Each `.mtv` file is the model's encoding of a short recording; `voices.json` has its language and transcript.

| Voice | Language | Gender | Seconds | Recording: dataset, split, id | Cleaned |
| --- | --- | --- | --- | --- | --- |
| `amelia` | English | female | 3.44 | Common Voice English, train, clip 20026430 | no |
| `oscar` | English | male | 3.60 | Common Voice English, validated, clip 18187914 | no |
| `jonas` | German | male | 3.20 | FLEURS `de_de`, dev, recording 10620521323866707798 | no |
| `lucia` | Spanish | female | 3.36 | FLEURS `es_419`, test, recording 3098223863013106026 | no |
| `camille` | French | female | 3.12 | FLEURS `fr_fr`, train, recording 12745701077789158996 | no |
| `wei` | Chinese | male | 3.44 | FLEURS `cmn_hans_cn`, train, recording 12644417971489582797 | no |
| `lena` | German | female | 3.52 | FLEURS `de_de`, train, recording 16645553644417742468 | no |
| `felix` | German | male | 3.83 | FLEURS `de_de`, test, recording 6774134272436393651 | yes |
| `carmen` | Spanish | female | 3.41 | FLEURS `es_419`, train, recording 3353234358838035223 | yes |
| `diego` | Spanish | male | 3.83 | FLEURS `es_419`, train, recording 6908508761478927925 | yes |
| `chloe` | French | female | 3.88 | FLEURS `fr_fr`, train, recording 12745701077789158996 | yes |
| `louis` | French | male | 3.10 | FLEURS `fr_fr`, train, recording 10564849115787213674 | yes |
| `giulia` | Italian | female | 3.67 | FLEURS `it_it`, test, recording 13824589797439107267 | no |
| `marco` | Italian | male | 3.10 | FLEURS `it_it`, train, recording 14046749918513250556 | no |
| `haruka` | Japanese | female | 3.74 | FLEURS `ja_jp`, train, recording 895146027735504638 | yes |
| `kenji` | Japanese | male | 3.35 | FLEURS `ja_jp`, test, recording 5184793863531216318 | yes |
| `minji` | Korean | female | 3.46 | FLEURS `ko_kr`, train, recording 386772794443253810 | no |
| `junho` | Korean | male | 3.56 | FLEURS `ko_kr`, test, recording 16212391279578882998 | yes |
| `rafael` | Portuguese | male | 3.11 | FLEURS `pt_br`, test, recording 16998522646680071214 | yes |
| `beatriz` | Portuguese | female | 3.70 | FLEURS `pt_br`, train, recording 15778619102129095205 | yes |
| `mei` | Chinese | female | 3.57 | FLEURS `cmn_hans_cn`, train, recording 16716578332575493870 | yes |
| `hao` | Chinese | male | 3.81 | FLEURS `cmn_hans_cn`, train, recording 8527210763050898399 | no |

Each voice is an excerpt of 3 to 4 seconds from one recording, encoded by the model. Recordings marked as cleaned were first processed with [NVIDIA NemotronLabs RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE), a speech enhancement model.

- **FLEURS** (Conneau et al., 2022), from Google, is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The id is the recording's file name in [the dataset](https://huggingface.co/datasets/google/fleurs), without `.wav`; the dataset calls the dev split "validation". The transcripts, as given in FLEURS, are taken from sentences in [FLoRes](https://github.com/facebookresearch/flores), which is under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **Mozilla Common Voice** recordings are under CC0 1.0. `amelia` and `oscar` are the recordings `common_voice_en_<id>.wav`; their split is the one in Common Voice 17.0.
