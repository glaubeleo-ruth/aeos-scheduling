# 위성 촬영 순서 최적화

민첩형 지구관측위성(AEOS) 1대가 촬영 요청 중 무엇을, 언제, 어떤 순서로 찍을지 정하는 최적화 수업 프로젝트.

## 문서

- [plan.md](plan.md): 단계와 일정
- [experiment.md](experiment.md): 실험 목록과 기록
- [agent.md](agent.md): AI 도우미 작업 지침
- [docs/01_problem_definition.md](docs/01_problem_definition.md): 문제 정의와 수리 모형
- [docs/algorithm.md](docs/algorithm.md): 알고리즘 설계
- [docs/decisions.md](docs/decisions.md): 결정 사항

## 폴더

```
src/aeos/      instance, transition, network, evaluate, mip, greedy, alns, scenarios, plot
notebooks/     Colab 노트북
scripts/       fetch_data.py (데이터 받기)
tests/         pytest 테스트
experiments/   configs/, results/
data/          raw/, processed/
figures/       그림
report/        제안서 페이지와 사진
```

## 시작하기 (Colab)

1. Colab에서 "GitHub에서 열기"로 `notebooks/00_setup_colab.ipynb`를 연다.
2. Colab Secrets에 `GITHUB_TOKEN`과 Gurobi 학술 WLS 라이선스 값을 넣는다 (노트북 안내 참고).
3. 노트북을 위에서부터 실행한다. 코드는 GitHub에서 받고, 데이터와 결과는 Google Drive의 `MyDrive/aeos-data`에 저장된다.

코드를 고친 뒤에는 로컬에서 push하고, Colab에서 첫 셀을 다시 실행해 받는다.

## 데이터

EOS-Bench (GitHub와 HuggingFace의 `Ethan19YQ/EOS-Bench`). 원본은 `data/raw/`에 두고 git에 올리지 않는다.
