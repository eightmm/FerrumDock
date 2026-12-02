# CLI 구현 인계

기준일: 2026-12-02. 현재 구현의 출발점과 다음 작업은 저장소 루트의
[PROJECT.md](../PROJECT.md), 에이전트 작업 규칙은 [AGENTS.md](../AGENTS.md)를 따른다.
실제 코드·PR·CI가 변경될 수 있으므로 문서 스냅샷으로 완료 상태를 단정하지 않는다.

## 현재 기준선과 목표

현재 main은 prepared `fdmol-v1` + PDBQT 기반 실험적 CPU/CUDA docking engine이다.
Vina/Vinardo, CUDA grid build 및 local optimizer, host MC, 단일 장치 `screen`이 동작한다.
raw preparation, GPU-resident MC, cross-ligand kernel, 완전한 비동기 실행 및 multi-GPU
검증은 아직 완성되지 않았다. 기존 FD-001 구현부터 반복해서 시작하지 않는다.

목표는 GPU empirical docking의 실제 성능 및 과학적 정확성을 확보하는 것이다.
Rust host/runtime는 유지하고 [#15](https://github.com/eightmm/FerrumDock/pull/15)의
cuda-oxide PoC 및 동등성 검증 후 GPU kernel을 단계적으로 Rust화한다.
기존 CUDA C++/PTX baseline을 검증 전 제거하지 않는다. Classical docking의 정확성,
처리량, 전처리/대량 실행 및 release 검증이 우선이다. AI rescoring은 이후 별도
승인된 FD-012로 진행하고, 먼저 Python-free 최종 rescoring, 필요시 native Rust
inference, 마지막으로 gradient refinement/guided search를 검토한다. 지금은 AI crate,
model dependency, conversion tool을 추가하지 않는다. 분자 graph/atom map, pose ID/frame,
score semantics, GPU buffer lease 경계만 기존 작업에서 보존한다.
[단계별 로드맵](../PROJECT.md#staged-product-development--classical-first-ai-later) 및
[scoring contract](scoring-extension-spec.md#4-deferred-external-adapter-boundary)를 참고한다.

## 시작 명령

```bash
git status --short --branch
git log -1 --oneline
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo run -p fd-cli -- status
cargo run -p fd-cli -- --help
cargo build --release --locked --offline -p fd-cli
```

Rust 1.85.1을 사용한다. 실제 GPU 실험은 할당받은 장치에서만 수행한다.
CI의 CPU 검증과 별도 GPU/chemistry backend 검증을 구분한다.

## 다음 CLI 에이전트에게 전달할 지시문

```text
AGENTS.md, PROJECT.md, README.md를 먼저 읽어라.
현재 branch/HEAD/working tree 및 열린 PR의 head/base, CI, 리뷰를 확인해라.
docs/implementation-plan.md, docs/implementation-backlog.md와 관련 상세 명세에서
해당 작업의 선행조건과 완료 기준을 확인해라.

이미 구현된 FD-001~008을 다시 구현하지 말고 현재 범위의 미완료 항목을 찾아라.
P0 workstream은 실제 cross-ligand CUDA / GPU-resident MC,
prepared prefetch → multi-GPU worker → output writer 검증 및 확장,
raw preparation → scorer별 atom typing parity, 외부 도킹 엔진 비교이다.
PROJECT.md의 PR 의존성(#7 → #9 → #11, 독립 #8/#10/#12/#13)을 현재 상태와 대조해라.
기존 PR에 해당되는 작업은 중복 PR을 만들지 말고 관련 branch를 개선해라.

각 단계에서 작고 검증 가능한 실제 코드를 구현하고 회귀 테스트를 추가해라.
CUDA kernel/ABI 변경에는 matching source/PTX와 실제 장치 검증이 필요하다.
CPU reference 결과, 논리 task/chain/attempt identity, atom mapping,
고정 scientific budget, 실패/취소/출력 accounting을 보존해라.
GPU나 pinned chemistry 환경이 없으면 해당 검증은 미완료로 명시해라.
수치 및 동작 검증을 통과하지 않은 기능을 기본값으로 승격하지 마라.
작업을 마칠 때 PR/commit, 테스트 결과, 남은 한계 및 다음 eligible task를 기록해라.
사용자가 지정한 publication 범위를 지키고 draft PR을 임의로 merge하지 마라.
```

## 상세 명세

[문서 목차](README.md)와 [구현 백로그](implementation-backlog.md)를 기준으로
선택한 작업의 상세 명세만 읽는다. [호환성/검증](compatibility-and-validation.md),
[CUDA backend](cuda-backend-spec.md), [실행/배포](runtime-and-release.md),
[벤치마크](benchmarks.md)는 실제 수행 범위에 따라 추가로 참조한다.
초기 bootstrap 단계의 지시문과 완료 상태는 Git 이력 및
[bootstrap validation](bootstrap-validation.md)에 남아 있다.
