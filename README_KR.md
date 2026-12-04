# 실행 안내 — Emergence Final Experiment v3.0

논문: **Emergence of Macroscopic Order through Microscopic Interactions: An Information-Theoretic and Computational Investigation**

## Windows에서 처음 실행하기

1. ZIP 전체를 예를 들어 `C:\research\Emergence_Final_Experiment`에 압축 해제한다. ZIP 안에서 직접 실행하지 않는다. OneDrive 동기화 폴더 대신 충분한 여유공간이 있는 로컬 폴더를 권장한다.
2. Python 3.11~3.13(64비트)을 설치한다. 설치되지 않았으면 https://www.python.org/downloads/ 에서 설치하고 명령 프롬프트에서 `py --version`을 확인한다.
3. `01_install.bat`를 실행한다. 인터넷 연결이 필요하다. 가상환경 `.venv`와 필요한 패키지를 설치한다.
4. `02_smoke_test.bat`를 실행한다. 정확 검산 → V1~V5 축소 검증 → 부호파일 독립 복호화 → manifest 검사를 수행한다. **이 자료는 논문 본실험 결과가 아니다.** 오류가 나면 화면과 `results\smoke\status.json`을 보내준다.
5. `03_benchmark.bat`를 실행한다. 사용자 PC에서 격자 갱신 속도, 전체 계획의 스핀 갱신 수, 저장 규모를 대략 출력한다. `benchmark_report.json`을 생성한다. 시뮬레이션만의 추정치이며 학습/부트스트랩/저장시간은 별도이다.
6. `Final_Experiment_Protocol.md`를 검토하고 본실험 범위를 선택한다. `04_run_core.bat`는 PC용 확정안(집중 L=8~64, 최대 4096스윕), `05_run_full.bat`는 논문 v2의 전체 규모(L=8~128, 최대 65536스윕)이다. 두 프로그램을 동시에 실행하거나 결과 확인 후 유리한 조건만 골라 합치지 않는다. core는 더 적은 계산량을 요구하지만 여전히 대규모 수치실험이다.
7. 진행 중에는 절전/자동 재시작을 방지한다. 필요시 Ctrl+C로 중단하고 동일 배치파일을 다시 실행한다. 원자료 생성은 16궤적 단위로 저장되고, 완료한 분석 셀은 건너뛴다. 저장 중 강제 종료보다 Ctrl+C 권장. 시작 전과 동일한 코드·설정·환경으로 재개해야 한다.
8. `06_export_core.bat` 또는 `07_export_full.bat`를 실행한다. 원자료 무결성을 확인하고 `results\core_summary.zip` 또는 `results\full_summary.zip`을 만든다. 먼저 해당 ZIP을 대화에 올려주면 된다. 원자료와 부호화 파일이 필요하면 아래 전체 내보내기 명령으로 별도 ZIP을 만든다.

## 명령 프롬프트 / PowerShell에서 실행

압축 해제 폴더에서 실행한다. 가상환경을 설치한 뒤 다음 명령은 모두 인터넷 없이 실행된다.

```bat
.venv\Scripts\python.exe run_all.py --profile core --plan
.venv\Scripts\python.exe run_all.py --profile core --modules V1
.venv\Scripts\python.exe run_all.py --profile core --modules V2
.venv\Scripts\python.exe run_all.py --profile core --modules V3,V5
.venv\Scripts\python.exe run_all.py --profile core --modules V4
```

V3/V5는 학습 궤적을 공유하므로 하나를 실행해도 두 분석이 함께 수행된다. `--modules` 없이 실행하면 전체를 진행한다. `--aggregate-only`는 완료 셀의 요약표만 다시 만든다. `--profile full`을 선택했다면 모든 명령의 profile과 결과 폴더를 full로 일치시킨다.

```bat
.venv\Scripts\python.exe audit_codes.py results\core
.venv\Scripts\python.exe export_results.py results\core --verify-only
.venv\Scripts\python.exe export_results.py results\core --summary-only
.venv\Scripts\python.exe export_results.py results\core
```

요약 ZIP은 큰 packed 원자료 `.npz`, 모델 `.bin`, 실제 부호 `.emc`를 제외한다. 원자료는 결과 폴더에 남는다. 전체 ZIP은 원 manifest와 모든 파일을 포함한다. 전체 부호 독립 재검사는 계산량이 있을 수 있다. 본실험 중 상태 확인은 `results\core\status.json`, 각 모듈 하위 `DONE.json`, `run_history.jsonl`로 가능하다.

## 출력물과 논문 연결

| 경로(결과폴더 아래) | 내용 | 논문 |
|---|---|---|
| V1/*/exact.csv | 정확 entropy, TC, block 분해, MI, Gibbs 검산 | 정보 재배치 |
| V2/*/replicas.csv, summary.csv | 궤적별 물리량·신뢰구간·상관 및 길이 | 물리적 질서 |
| V2/*/block_counts.npz | 블록 카운트 `[time,replica,alphabet]` | 정보량 재검산 |
| V3_V5/*/rep*/representation.csv | 학습예산별 표현, eigengap, 대조, 예측 skill | 표현 발견 |
| V3_V5/*/rep*/predictions.csv, oracle.csv | 시험 예측·오차·oracle 비교 | 예측 |
| V3_V5/*/rep*/timing.csv, timing_bootstrap.csv, skill_bands.csv | 최초/확인/검열 시점 및 불확실성 | 창발 시점 |
| V4/*/rep*/development.csv, selection.json, coding.csv, short_records.csv | 선택 과정, 실제 기술비용, 재사용 준비 | 알고리즘적 창발 |
| V4/*/rep*/coding_order.npz, models/*.bin, *.emc | 순서, 헤더 및 조건부 bitstream | 재현성 |
| V4_transfer, V4_size_transfer | 환경·초기조건·규모 전이 | 재사용성 |
| summary/*.csv | 전체 완료 셀의 요약, 순서 빈도, 규모 지수, Holm 보정, 기술 비용 차이 | 최종 그림·표 |
| frozen_config.json, code_hashes.json, environment.json, manifest.json, status.json | 설정, 환경, 코드/자료 해시, 상태 | 실행 증빙 |

`TC4`와 `TC9`는 각각 2×2/3×3 블록의 4개/9개 변수 총상관량이며 전체 격자의 총상관량이 아니다. `m`은 부호 있는 자화량, `abs_m`은 절대자화량, `Cquarter`는 L/4 상관, `E_t`는 표현 회복 시점, `Estrong_t`는 지속성 대비 강한 기준이다. CSV의 빈 값은 미측정/정의 불가능/검열된 값이며 0으로 대체하지 않는다. `gain_vs_uniform_d1`이 양수이면 발견 모델의 총 bit 수가 알려진 자화량 기준보다 작다. 동일 실험 내부 시간관측은 서로 독립이 아니다.

## 환경/범위 및 문제 해결

- 개발환경에서는 Linux/Python 3.13.5에서 테스트하였다. Windows 자체는 미검증이다. 패키지는 범용 Python 코드와 NumPy/SciPy/Numba/scikit-learn을 사용한다. 설치 오류가 있으면 Python 64비트 버전 및 pip 오류 메시지를 확인한다. 검증 환경 버전은 `requirements-tested.txt` 참고.
- 필요한 메모리와 여유공간은 하드웨어/프로필에 따라 크게 달라진다. full은 대형 격자 및 다수의 학습 재적합 때문에 특히 무거울 수 있다. 먼저 benchmark를 실행한다. 결과 폴더와 ZIP을 저장할 추가 디스크 공간도 확보한다.
- Numba의 첫 실행은 JIT 컴파일이 포함된다. 이후에도 큰 셀의 분석 단계는 오래 걸릴 수 있다. `--modules`로 분리하면 모듈 단위 실행이 가능하다.
- 동일 출력 폴더에 여러 프로세스를 동시에 실행하지 않는다. 코드, 환경, 프로필 또는 실험조건을 바꾸면 다른 출력 폴더를 사용한다. 본실험 결과를 확인하기 전에 범위를 정한다. 재개 시 구성이 다르다는 오류가 나면 기존 결과를 삭제하지 말고 오류를 전달한다.
- 결과에 따라 파라미터를 조정하지 않는다. `smoke`는 독립 기술 검사이며 본실험에 합산하지 않는다. core/full은 공통 마스터 시드이므로 중복 조건을 독립 반복으로 합산하지 않는다. 결과가 부정적이어도 그대로 업로드한다.
