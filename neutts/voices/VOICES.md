# Stock voices

Each `.mtv` file is the model's encoding of a short recording; `voices.json` has its language and transcript.

| Voice | Language | Gender | Seconds | Recording: dataset, split, id | Cleaned |
| --- | --- | --- | --- | --- | --- |
| `arthur` | English | male | 2.24 | VCTK 0.92, speaker p232, sentence 010, microphone 1 | yes |
| `nora` | English | female | 3.44 | FLEURS `en_us`, train, recording 16941394748691877131 | yes |
| `jonas` | German | male | 3.20 | FLEURS `de_de`, dev, recording 10620521323866707798 | no |
| `lena` | German | female | 3.52 | FLEURS `de_de`, train, recording 16645553644417742468 | no |
| `javier` | Spanish | male | 3.20 | FLEURS `es_419`, test, recording 11013431883875309605 | yes |
| `valeria` | Spanish | female | 3.52 | FLEURS `es_419`, train, recording 16195754677395936429 | yes |
| `camille` | French | female | 3.12 | FLEURS `fr_fr`, train, recording 12745701077789158996 | no |
| `louis` | French | male | 3.12 | FLEURS `fr_fr`, train, recording 10564849115787213674 | yes |
| `elise` | French | female | 3.36 | FLEURS `fr_fr`, test, recording 16238108457719488387 | yes |
| `giulia` | Italian | female | 3.68 | FLEURS `it_it`, test, recording 13824589797439107267 | no |
| `luca` | Italian | male | 3.92 | FLEURS `it_it`, dev, recording 10020283897811844164 | yes |
| `haruka` | Japanese | female | 3.76 | FLEURS `ja_jp`, train, recording 895146027735504638 | yes |
| `ren` | Japanese | male | 3.44 | FLEURS `ja_jp`, test, recording 4037193161456241846 | yes |
| `minji` | Korean | female | 3.52 | FLEURS `ko_kr`, train, recording 386772794443253810 | no |
| `junho` | Korean | male | 3.60 | FLEURS `ko_kr`, test, recording 16212391279578882998 | yes |
| `rafael` | Portuguese | male | 3.12 | FLEURS `pt_br`, test, recording 16998522646680071214 | yes |
| `sofia` | Portuguese | female | 3.20 | FLEURS `pt_br`, train, recording 8500588523962531896 | yes |
| `wei` | Chinese | male | 3.44 | FLEURS `cmn_hans_cn`, train, recording 12644417971489582797 | no |
| `lin` | Chinese | female | 3.76 | FLEURS `cmn_hans_cn`, dev, recording 17026845897337153619 | yes |
| `jun` | Chinese | male | 3.28 | FLEURS `cmn_hans_cn`, test, recording 3985004303504002085 | yes |

These voices of earlier versions still work, with a warning, and will be removed in a later version:

| Voice | Language | Gender | Seconds | Recording: dataset, split, id | Cleaned | Use instead |
| --- | --- | --- | --- | --- | --- | --- |
| `amelia` | English | female | 3.44 | Common Voice English, train, clip 20026430 | no | `nora` |
| `oscar` | English | male | 3.60 | Common Voice English, validated, clip 18187914 | no | `arthur` |
| `lucia` | Spanish | female | 3.36 | FLEURS `es_419`, test, recording 3098223863013106026 | no | `valeria` |
| `felix` | German | male | 3.84 | FLEURS `de_de`, test, recording 6774134272436393651 | yes | `jonas` |
| `carmen` | Spanish | female | 3.44 | FLEURS `es_419`, train, recording 3353234358838035223 | yes | `valeria` |
| `diego` | Spanish | male | 3.84 | FLEURS `es_419`, train, recording 6908508761478927925 | yes | `javier` |
| `chloe` | French | female | 3.92 | FLEURS `fr_fr`, train, recording 12745701077789158996 | yes | `elise` |
| `marco` | Italian | male | 3.12 | FLEURS `it_it`, train, recording 14046749918513250556 | no | `luca` |
| `kenji` | Japanese | male | 3.36 | FLEURS `ja_jp`, test, recording 5184793863531216318 | yes | `ren` |
| `beatriz` | Portuguese | female | 3.76 | FLEURS `pt_br`, train, recording 15778619102129095205 | yes | `sofia` |
| `mei` | Chinese | female | 3.60 | FLEURS `cmn_hans_cn`, train, recording 16716578332575493870 | yes | `lin` |
| `hao` | Chinese | male | 3.84 | FLEURS `cmn_hans_cn`, train, recording 8527210763050898399 | no | `jun` |

Each voice is about 2 to 4 seconds of one recording, encoded by the model. In each language, the voice listed first is the default. Recordings marked as cleaned were first processed with [NVIDIA NemotronLabs RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE), a speech enhancement model.

- **FLEURS** (Conneau et al., 2022), from Google, is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The id is the recording's file name in [the dataset](https://huggingface.co/datasets/google/fleurs), without `.wav`; the dataset calls the dev split "validation". The transcripts, as given in FLEURS, are taken from sentences in [FLoRes](https://github.com/facebookresearch/flores), which is under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **VCTK Corpus 0.92** (Yamagishi, Veaux and MacDonald, 2019), from the University of Edinburgh, is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `arthur` is the file `p232_010_mic1.flac` of [the corpus](https://doi.org/10.7488/ds/2645); the speaker is from Southern England.
- **Mozilla Common Voice** recordings are under CC0 1.0. `amelia` and `oscar` are the recordings `common_voice_en_<id>.wav`; their split is the one in Common Voice 17.0.
