# AI 작업 지침

이 프로젝트에서 AI 도우미(Claude 등)가 따를 규칙이다. 작업을 시작하기 전에 이 파일과 `plan.md`를 먼저 읽는다.

## 프로젝트 한 줄 요약

위성 16대가 궤도를 돌며 촬영 요청 중 일부를 골라 어느 위성이 언제 찍을지 정하는 문제를, 촬영 기회 네트워크 위에서 위성마다 경로를 고르는 문제로 풀고, 제안 해법 LR-DP를 탐욕, ALNS, Gurobi와 비교하는 최적화 수업 프로젝트. (2026-11-23에 위성 1대에서 16대로 범위를 넓혔다. 이유는 `docs/decisions.md` 3절)

## 먼저 읽을 문서

| 문서 | 내용 |
|---|---|
| `plan.md` | 단계, 일정, 정해진 것과 아직 정하지 않은 것 |
| `docs/01_problem_definition.md` | 기호, 네트워크, 수리 모형, 가정 |
| `docs/algorithm.md` | 휴리스틱 설계 |
| `docs/decisions.md` | 확정한 알고리즘, 파라미터, 범위 |
| `experiment.md` | 실험 목록, 지표, 기록 양식 |

## 폴더 구조

```
plan.md, experiment.md, agent.md, README.md
docs/          문제 정의, 알고리즘 설계
src/aeos/      코드 (모듈 하나가 역할 하나)
notebooks/     Colab 노트북. 계산 로직은 넣지 않고 src/aeos를 불러 쓴다
experiments/   configs/ 설정, results/ 결과 (git에 올리지 않음)
data/          raw/ 원본, processed/ 가공본 (git에 올리지 않음)
figures/       보고서용 그림
report/        제안서 페이지와 사진
```

## 작업 규칙

- 실행 환경은 Google Colab CPU 런타임이다. Colab CLI(`colab`)로 실험마다 고용량 세션 (8코어, 50GB)을 만든다. GPU 세션은 만들지 않는다 (이 프로젝트는 GPU를 쓰지 않는다). 사용자의 다른 세션 (A100 등)은 건드리지 않는다.
- 비교 수치는 Colab에서 잰다. 로컬 (맥북, 메모리 8GB, Colab보다 약 2배 빠름)은 시제품과 확인용이다. 로컬의 `data/processed/`에는 0~48시간만 잘라 둔 데이터가 있다. 디스크 여유가 적으니 큰 파일을 로컬에 만들지 않는다.
- 긴 Colab 실험은 실행 중에 결과를 주기적으로 (10분마다) 내려받는다. 세션이 끊기면 결과가 사라진다 (E15).
- 가상 인스턴스 생성기를 만들지 않는다. 실제 EOS-Bench 데이터로 검증한다. 손으로 검산하는 아주 작은 예는 테스트에만 둔다.
- 데이터는 사용자가 허락한 것만 받는다. 현재 쓰는 묶음: `output_s20`, `output_re_s20` (주 문제), `output_s1`, `output_re_s1` (테스트). 그 밖의 묶음은 먼저 묻는다.
- 코드는 GitHub 비공개 저장소 `aeos-scheduling`으로 옮긴다. 로컬에서 고치고 push한 뒤 Colab에서 pull한다. 데이터와 결과는 Drive의 `MyDrive/aeos-data`에 둔다.
- 커밋과 push는 사용자가 요청할 때만 한다.
- Gurobi 라이선스 파일(`gurobi.lic`)은 사용자의 로컬에만 있다. 세션을 새로 만들면 `colab upload`로 `/content/gurobi.lic`에 올리고 `GRB_LICENSE_FILE`로 가리킨다. 저장소, 노트북, 대화에 값을 적지 않는다.
- 모든 해법의 결과는 `aeos.evaluate`로 검사한다. 평가기를 거치지 않은 숫자는 보고하지 않는다.
- 측정하지 않은 숫자는 "추정"이라고 적는다. 측정한 뒤에는 추정치를 실측값으로 바꾼다.
- 범위를 바꾸는 결정(위성 수, 제약 추가, 알고리즘 변경)은 사용자에게 먼저 묻고, 정해지면 `plan.md`에 적는다.
- 실험을 돌리면 `experiment.md`의 기록에 추가한다.
- 문서와 주석은 한국어로 쓴다. 코드의 이름은 영어로 쓴다.
- 설명은 그림이나 표를 먼저 쓴다. 사용자는 글만 있는 설명보다 시각 자료를 선호한다.

## 코드 규칙

- Python 3.10 이상 문법, 타입 힌트 사용.
- 데이터 구조는 `dataclass`로 만든다 (`Instance`, `Task`, `Window`, `Solution`).
- 시간 단위는 초, 각도 단위는 도(degree)로 통일한다.
- 난수는 `numpy.random.default_rng(seed)`만 쓴다.
- 해법 함수의 형태를 맞춘다: `solve(instance, config) -> Solution`.

## 하지 말 것

- 궤도 역학이나 가시성 계산을 새로 구현하지 않는다. EOS-Bench가 준 값을 쓴다.
- TSP, 일반 VRP처럼 보이게 문제를 단순화하지 않는다.
- 통계나 벤치마크 결과를 지어내지 않는다.
