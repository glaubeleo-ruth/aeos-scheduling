# 위성 촬영 순서 최적화

[English](README.md) · **한국어**

민첩형 지구관측위성(AEOS) 16대가 촬영 요청 약 2,800건 가운데 무엇을, 어느 위성이, 언제 찍을지 정하는 최적화 수업 프로젝트.
촬영 기회 네트워크 위에서 위성마다 경로를 하나씩 고르는 문제로 보고, 제안 해법 LR-DP (라그랑주 가격 + 위성별 경로 DP)를
탐욕, ALNS, Gurobi와 같은 시간 예산 (60초, 300초)으로 비교한다.

## 결과

![같은 계산 시간에서 해법별 갭 (E17)](figures/fig18_compare.png)

| 해법 (주 문제 24시간 6개, E17) | 60초 평균 갭 | 300초 평균 갭 | 48시간 3개 이익 (60초 / 300초) | ALNS보다 좋은 인스턴스 |
|---|---:|---:|---|---|
| Gurobi (8스레드) | 6개 중 5개 해 없음 | 6.88% (1200초 0.08%) | 메모리 초과 | 0 / 9 |
| ALNS (1스레드, 시드 5개 평균) | 1.98% | 1.27% | 15,509 / 15,541 | 기준 |
| **LR-DP (1스레드)** | **0.45%** | **0.14%** | **15,527 / 15,556** | **9 / 9 (60초, 300초 모두)** |

갭은 촬영 시작 후보를 10초 간격으로 고른 모형의 상한 대비 차이다. 수치는 모두 `aeos.evaluate`로 검사한 값이며, 자세한 비교와 해석은 보고서 D장에 있다.

## 보고서

| 파일 | 내용 |
|---|---|
| [report/report_AB.pdf](report/report_AB.pdf) | 제출용 보고서 (PDF) |
| [report/report_AB.md](report/report_AB.md) | 보고서 원문. `bash report/build.sh`로 HTML·PDF를 만든다 |
| [report/report_AB.ipynb](report/report_AB.ipynb) | 실행한 노트북판. `python scripts/build_notebook.py`로 원문에서 만든다 |
| `report/report_AB.html`, `report/report_AB_notebook.html` | 웹판 (애니메이션 포함). 내려받아 브라우저로 연다 |

## 문서

- [plan.md](plan.md): 단계와 일정
- [experiment.md](experiment.md): 실험 목록과 기록
- [agent.md](agent.md): AI 도우미 작업 지침
- [docs/01_problem_definition.md](docs/01_problem_definition.md): 문제 정의와 수리 모형
- [docs/algorithm.md](docs/algorithm.md): 알고리즘 설계
- [docs/decisions.md](docs/decisions.md): 결정 사항

## 폴더

```
src/aeos/      instance, transition, network, schedule, evaluate   (데이터, 네트워크, 평가기)
               greedy, alns, mip, gurobi_log                     (비교 해법)
               path_dp, lrdp                                     (제안 해법 LR-DP)
               lagrange, scenarios, plot                         (E11의 라그랑주 시도, 시나리오, 그림)
notebooks/     Colab 노트북
scripts/       fetch_data.py (데이터 받기), slice_data.py (위성 20대 파일에서 필요한 구간만 남기기)
tests/         pytest 테스트
experiments/   run_e*.py (실험 실행), configs/, results/ (E15·E16이 본 비교)
data/          raw/, processed/
figures/       보고서 그림 (fig*.png, fig*.gif, report_*.png)
report/        보고서 원문·빌드 스크립트·결과물 (report_AB.*), 제안서 페이지, 사진 (img/)
```

## 시작하기 (Colab)

1. Colab에서 "GitHub에서 열기"로 `notebooks/00_setup_colab.ipynb`를 연다.
2. Colab Secrets에 `GITHUB_TOKEN`과 Gurobi 학술 WLS 라이선스 값을 넣는다 (노트북 안내 참고).
3. 노트북을 위에서부터 실행한다. 코드는 GitHub에서 받고, 데이터와 결과는 Google Drive의 `MyDrive/aeos-data`에 저장된다.

코드를 고친 뒤에는 로컬에서 push하고, Colab에서 첫 셀을 다시 실행해 받는다.

## 데이터

EOS-Bench (GitHub와 HuggingFace의 `Ethan19YQ/EOS-Bench`). 원본은 `data/raw/`에 두고 git에 올리지 않는다.
주 문제는 `output_s20` (dist0, dist1)과 `output_re_s20` (도시 10개)를 쓴다.

```
python scripts/fetch_data.py output_s20 output_re_s20
python scripts/slice_data.py --end-h 144 output_s20 output_re_s20
python experiments/run_e15.py --horizons 24 --out experiments/results/E16
```
