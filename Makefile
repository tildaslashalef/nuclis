# nuclis task runner: thin wrappers around `zig build`. Run `make help`.
#
# Variables (override on the command line, e.g. `make bench MODEL=/x.gguf`):
#   MODEL     GGUF path for full-model targets (default: the pinned artifact)
#   OPT       Zig optimize mode for build and GPU targets (ReleaseSafe)
#   BACKEND   cpu | metal for bench and shot (metal)
#   PROMPT    prompt text for bench and trace
#   ARGS      extra arguments, passed through by every target that runs something
#   PREFIX    install root for `make install` ($(HOME)/.local: the binary goes to $(PREFIX)/bin)
#   NAME      verify, gate, workload: which (a name or a glob)
#   MODE      trace: `capture` for a .gputrace instead of a Metal System Trace
#   V         release: the version
#   TARGET    fuzz: the fuzz target (without it, the list); SECONDS its budget
#   VARIANT   agent-eval: the label of the run (baseline)
#   BASE      verify-auto, verify-changed: the revision to compare against
#   CAPTURE   bench-kernels, bench-matvec-rows, bench-attention: the kernels to capture
#   LINUX_OPT, LINUX_PREFIX  build-linux: the optimize mode (Debug) and the install prefix

ZIG      ?= zig
# The main checkout, whose global Zig cache and downloads its worktrees share.
MAIN_ROOT := $(abspath $(dir $(shell git rev-parse --path-format=absolute --git-common-dir 2>/dev/null || echo .git)))
# `zig build` reads the global cache location from the environment only.
export ZIG_GLOBAL_CACHE_DIR ?= $(MAIN_ROOT)/.zig-cache/global
OPT      ?= ReleaseSafe
MODEL    ?= $(HOME)/.nuclis/models/unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf
BACKEND  ?= metal
VARIANT  ?= baseline
PROMPT   ?= Write a Zig function that reverses a string.
ARGS     ?=
PREFIX   ?= $(HOME)/.local
BIN      := ./zig-out/bin/nuclis
GATES    := ./zig-out/bin/nuclis-gates
VERIFY   := ./zig-out/bin/nuclis-verify
# The Linux build: CPU only, x86-64 with AVX2 and glibc 2.35 or newer.
LINUX_TARGET := x86_64-linux-gnu.2.35
LINUX_CPU    := x86_64_v3
LINUX_OPT    ?= Debug
LINUX_PREFIX ?= .zig-cache/linux
METAL    := -Dmetal=true -Doptimize=$(OPT)
# Every Zig source tree, named so `fmt` never walks into .worktrees/.
ZIG_SOURCES := build.zig build.zig.zon cli/ inference/ huggingface/ tools/ term/ app/ agent/ server/ verify/ fixtures/
# The Python scripts' tools, pinned and fetched by uv (pyproject.toml).
RUFF    := uvx ruff@0.14.11
PYRIGHT := uvx basedpyright@1.40.1

.DEFAULT_GOAL := build
.PHONY: help _build build build-linux install fmt watch check check-gpu verify verify-all test-linux fuzz bench shot trace gen release-draft release clean distclean \
        arch-check fmt-check fmt-py lint-py input-safety kernel-hashes-check scripts-validate test test-metal test-tiny test-tiny-all test-hf hf-downloader \
        gates-tool verify-auto verify-release verify-long verify-cpu verify-changed sweep gate gates-list gates-costs gates-validate \
        verify-tool verify-validate \
        workload workloads-list workloads-validate speed speed-base spec-matrix bench-profile bench-kernels bench-matvec-split bench-matmul bench-matvec-rows bench-experts bench-attention agent-eval playground \
        api-check eval-corpus speech-corpus index docs-facts-bin docs-gen docs-facts-check docs-check capture

help: ## Show this help
	@awk 'BEGIN{FS=":.*##"} /^# ---- transition/{print "\n  transition targets:"} /^[a-zA-Z_-]+:.*##/{printf "  \033[36m%-24s\033[0m %s\n",$$1,$$2}' $(MAKEFILE_LIST)
	@echo; echo "Variables: MODEL OPT BACKEND PROMPT ARGS PREFIX NAME MODE V TARGET VARIANT BASE CAPTURE LINUX_OPT LINUX_PREFIX  (see Makefile header)"

# ---- build -----------------------------------------------------------------

_build:
	$(ZIG) build -Doptimize=$(OPT)

build: ## Release build (Metal is on by default on Apple Silicon)
	$(ZIG) build -Doptimize=$(OPT) $(ARGS)

# Into its own prefix so ./zig-out keeps this machine's binary.
build-linux: ## Cross-compile the CPU-only Linux build into $(LINUX_PREFIX) (compiles only; make test-linux runs its tests)
	$(ZIG) build -Dmetal=false -Doptimize=$(LINUX_OPT) -Dtarget=$(LINUX_TARGET) -Dcpu=$(LINUX_CPU) --prefix $(LINUX_PREFIX) $(ARGS)

# The old binary is removed before the copy, never overwritten in place: on
# Apple Silicon the kernel keeps the old file's code signature cached, and a
# binary rewritten under it is killed at launch.
install: _build ## Install the build as PREFIX/bin/nuclis (PREFIX=~/.local by default)
	@mkdir -p "$(PREFIX)/bin"
	@rm -f "$(PREFIX)/bin/nuclis"
	@cp $(BIN) "$(PREFIX)/bin/nuclis"
	@echo "installed $(PREFIX)/bin/nuclis ($$("$(PREFIX)/bin/nuclis" --version))"
	@case ":$$PATH:" in *":$(PREFIX)/bin:"*) ;; *) echo "note: $(PREFIX)/bin is not on PATH";; esac
	@echo "shell completion: nuclis completion --help"

fmt: ## Format the Zig sources, build files, and Python scripts in place
	$(ZIG) fmt $(ZIG_SOURCES)
	$(RUFF) format scripts

watch: ## Compile errors on every save, in about 0.25 s (Ctrl-C to stop)
	$(ZIG) build check -fincremental --watch $(ARGS)

# ---- checks ----------------------------------------------------------------

check: fmt-check lint-py input-safety kernel-hashes-check arch-check test gates-validate verify-validate workloads-validate scripts-validate docs-facts-check ## Fast check: formats, Python lint, input safety, kernel hashes, package boundaries, unit tests, manifests, scripts, docs facts (no GPU)

# The application packages reach inference through its public root only; the
# root build.zig already refuses any import outside the layering.
arch-check: ## No family, audio, or vision internals of inference named in cli/, term/, app/, agent/, or server/
	@if grep -rEn --include='*.zig' 'inference\.(models|audio|vision|families)\.' cli term app agent server; then \
	  echo "arch-check: reach these through inference's public root" >&2; exit 1; \
	fi

check-gpu: ## Metal kernel checks and active tiny-model checks (needs a Metal device, no download)
	$(ZIG) build test-metal $(METAL) $(ARGS)
	$(ZIG) build test-tiny $(METAL) $(ARGS)

verify: eval-corpus gates-tool ## The fast Metal tier, or one gate or pattern with NAME=gemma4-e4b-trace-f16, NAME='qwen4-*'
	$(if $(NAME),$(GATES) --gate $(NAME) $(ARGS),$(GATES) --tier verify $(ARGS))

verify-all: eval-corpus gates-tool ## Every tier, strict: verify, verify-release, verify-long, verify-cpu (hours; before a tag)
	$(GATES) --tier verify --strict $(ARGS)
	$(GATES) --tier verify-release --strict $(ARGS)
	$(GATES) --tier verify-long --strict $(ARGS)
	$(GATES) --tier verify-cpu --strict $(ARGS)

TEST_LINUX := $(MAIN_ROOT)/scripts/local/test-linux.sh
test-linux: ## The Linux build's tests on a Linux machine, through the main checkout's untracked scripts/local/test-linux.sh
	@if [ ! -x "$(TEST_LINUX)" ]; then \
	  echo "test-linux: $(TEST_LINUX) is missing or not executable; write it (untracked) to build with make build-linux and run the tests on a Linux machine" >&2; \
	  exit 1; \
	fi
	"$(TEST_LINUX)" $(ARGS)

fuzz: ## One fuzz test under the fuzzer for SECONDS (default 60): TARGET=NAME; without TARGET, the list
	python3 scripts/gate/fuzz.py $(if $(TARGET),--target $(TARGET) --seconds $(or $(SECONDS),60),--list) $(ARGS)

# ---- run and measure (always the freshly built binary) --------------------

bench: _build ## Repeated prefill/decode measurement of MODEL
	$(BIN) bench --backend $(BACKEND) --model "$(MODEL)" --prompt "$(PROMPT)" --max-tokens 64 --ctx-size 2048 $(ARGS)

shot: _build ## Drive `nuclis agent` in a Rex terminal and capture its screen: make shot ARGS='until=ready,60 capture=idle --stop' (scripts/app/tui-shot.py --help)
	python3 scripts/app/tui-shot.py --command "$(BIN) agent --backend $(BACKEND) --model $(MODEL)" $(ARGS)

# Xcode Instruments and the Metal debugger, reached per process (AGENTS.md §
# Local toolchain); output stays under .zig-cache/trace. RUN="BINARY ARGS"
# launches that command instead of `bench`; under MODE=capture it must take
# `--capture PATH`, as a family check's --bench does.
XCODE_DEV   ?= /Applications/Xcode.app/Contents/Developer
TRACE_OUT   ?= .zig-cache/trace/bench.trace
CAPTURE_OUT ?= .zig-cache/trace/decode.gputrace
RUN ?=
MODE ?=
trace: _build ## Metal System Trace of one `bench` run (or RUN="BINARY ARGS") under xctrace; MODE=capture: one decode step into a .gputrace for Xcode
ifeq ($(MODE),capture)
	mkdir -p $(dir $(CAPTURE_OUT)) && rm -rf "$(CAPTURE_OUT)"
	MTL_CAPTURE_ENABLED=1 $(if $(RUN),$(RUN) --capture "$(CAPTURE_OUT)",$(BIN) bench --backend metal --model "$(MODEL)" --prompt "$(PROMPT)" --max-tokens 8 \
	  --ctx-size 2048 --repeat 1 --warmup 0 --capture "$(CAPTURE_OUT)" $(ARGS))
	@echo "open $(CAPTURE_OUT)   # Xcode: Metal debugger, Performance / Counters"
else
	mkdir -p $(dir $(TRACE_OUT)) && rm -rf "$(TRACE_OUT)"
	DEVELOPER_DIR=$(XCODE_DEV) xcrun xctrace record --template 'Metal System Trace' --instrument 'Metal GPU Counters' \
	  --output "$(TRACE_OUT)" --no-prompt --launch -- \
	  $(if $(RUN),$(RUN),$(BIN) bench --backend metal --model "$(MODEL)" \
	  --prompt "$(PROMPT)" --max-tokens 64 --ctx-size 2048 --repeat 1 --warmup 1 $(ARGS))
	DEVELOPER_DIR=$(XCODE_DEV) xcrun xctrace export --input "$(TRACE_OUT)" --toc | grep -o '<table schema="metal-gpu[^"]*"' | sort -u
endif

# ---- generated files ---------------------------------------------------------

gen: index docs-gen ## Rewrite app/catalog.json, docs/facts.json, and every generated block in the documents

# ---- releases ----------------------------------------------------------------

release-draft: ## What landed since the last tag, the suggested version, where the highlights go
	python3 scripts/repo/release.py --self-test
	python3 scripts/repo/release.py draft $(ARGS)

release: ## On the user's word only: the annotated tag V=X.Y.Z on main, pushed (scripts/repo/release.py tag)
	python3 scripts/repo/release.py tag "$(V)" $(ARGS)

# ---- housekeeping ----------------------------------------------------------

clean: ## Remove build outputs (keeps the caches and .reference/)
	rm -rf zig-out

distclean: clean ## Also remove .zig-cache (builds, traces, results; .reference/ is kept)
	rm -rf .zig-cache

# ---- transition targets ----------------------------------------------------
# Still used by the gates, the manifests, and the scripts until the verify/,
# bench/, and docs/ rewrites replace them.

fmt-check: ## Fail if any Zig source is not formatted
	$(ZIG) fmt --check $(ZIG_SOURCES)

fmt-py: ## Format the Python scripts in place (ruff)
	$(RUFF) format scripts

lint-py: ## Lint, format-check, and type-check the Python scripts (ruff, basedpyright)
	$(RUFF) check scripts
	$(RUFF) format --check scripts
	$(PYRIGHT) scripts

input-safety: ## No panic, assert, unchecked cast, or forced optional on outside input without a `// checked:` reason
	python3 scripts/repo/input-safety-check.py --self-test
	python3 scripts/repo/input-safety-check.py

kernel-hashes-check: ## No Metal function modified or added since the baseline in the main checkout's .zig-cache (whole ones may go; passes without a baseline)
	python3 scripts/repo/kernel-hashes-check.py --self-test
	python3 scripts/repo/kernel-hashes-check.py

scripts-validate: ## The self-tests of the script helpers: the shared server module and the screenshot harness (no model)
	python3 scripts/lib/serve.py
	python3 scripts/app/tui-shot.py --self-test

test: ## Default unit tests (no model, no GPU)
	$(ZIG) build test --summary all

test-metal: ## GPU kernel fixture/lifecycle checks (needs a Metal device, no model)
	$(ZIG) build test-metal $(METAL)

test-tiny: ## Metal against the CPU reference on active generated models (needs a Metal device, no download)
	$(ZIG) build test-tiny $(METAL)

test-tiny-all: ## Metal against the CPU reference on every generated model, archived families included
	$(ZIG) build test-tiny $(METAL) -- all

test-hf: ## Offline tests of the huggingface package only (`make test` includes them)
	$(ZIG) build test-hf

hf-downloader: ## Build the package's standalone downloader (zig-out/bin/hf-downloader)
	$(ZIG) build hf-downloader -Doptimize=$(OPT)

# Every model-specific numerical check is a gate in gates.json, run by the
# Zig runner in tools/gates. A pass is remembered; ARGS=--no-cache runs it again.

gates-tool: ## Build the gate runner (zig-out/bin/nuclis-gates)
	$(ZIG) build gates-tool -Doptimize=$(OPT)

BASE ?= HEAD
verify-auto: eval-corpus gates-tool ## What a change needs: the model-free checks its paths select, the gates its impact selects, then the tiers it requires
	$(GATES) --auto $(if $(filter command line,$(origin BASE)),$(BASE)) $(ARGS)

verify-release: eval-corpus gates-tool ## Whole-file acceptance before a release: 8-window perplexities, draft statistics, second sizes of a verify path
	$(GATES) --tier verify-release --strict $(ARGS)

verify-long: eval-corpus gates-tool ## The long-context tier: when a unit touches attention, the caches, or a windowed schedule
	$(GATES) --tier verify-long $(ARGS)

verify-cpu: gates-tool ## The CPU-reference tier (hours): when a unit changes what the CPU reference computes
	$(GATES) --tier verify-cpu $(ARGS)

verify-changed: eval-corpus gates-tool ## The gates the change from $(BASE) selects (BASE=HEAD, untracked files count); ARGS='--tier verify-long' for that tier
	$(GATES) --changed $(BASE) $(ARGS)

sweep: eval-corpus gates-tool ## Every tier's gates not already cached, cheapest first, with skips reported
	$(GATES) --sweep $(ARGS)

gate: eval-corpus gates-tool ## Gates by name or pattern (make verify NAME=... does the same; ARGS=--dry-run prints the commands)
	$(GATES) --gate $(NAME) $(ARGS)

gates-list: gates-tool ## Every gate with its tier, family, model, evidence, and last seconds
	$(GATES) --list

gates-costs: gates-tool ## Each tier's and the canaries' last passing seconds against their budgets, as Markdown
	$(GATES) --costs

gates-validate: gates-tool ## Validate gates.json against the tree (no model)
	$(GATES) --validate

# The manifest runner beside it, over one verify.zon per family and the
# server's, and the .nutr trace tools (pack, unpack, verify, inspect, compare).

verify-tool: ## Build the manifest gate runner and trace tools (zig-out/bin/nuclis-verify)
	$(ZIG) build verify-tool -Doptimize=$(OPT)

verify-validate: verify-tool ## Validate every verify.zon manifest against the tree (no model; passes with none yet)
	$(VERIFY) --validate

# Every benchmark workload is data in workloads.json; reports are saved under
# .zig-cache/bench/<workload>/.

workload: ## Run workloads by name or glob: make workload NAME=qwen4/prose512 (ARGS=--dry-run)
	python3 scripts/bench/workloads.py --run $(NAME) $(ARGS)

workloads-list: ## Every workload with its model's status, shape, and evidence
	python3 scripts/bench/workloads.py --list

workloads-validate: ## Validate workloads.json and the bench scripts' self-tests (no model)
	python3 scripts/bench/workloads.py --validate
	python3 scripts/bench/bench-report.py --self-test
	python3 scripts/bench/speed.py --self-test
	python3 scripts/bench/spec-matrix.py --self-test
	python3 scripts/bench/nuclis-baseline.py --self-test

speed-base: _build ## Save the built binary as the speed loop's base (.zig-cache/speed/base, with its revision)
	python3 scripts/bench/speed.py --save-base

speed: _build ## Interleaved A/B of the tree against the base: make speed ARGS='--contexts 512,4096 --model inkling2'
	python3 scripts/bench/speed.py $(ARGS)

spec-matrix: _build ## Real speculation, off/on pairs per cell: make spec-matrix ARGS='--model qwen4 --drafts 2-7'
	python3 scripts/bench/spec-matrix.py $(ARGS)

bench-profile: _build ## Per-kernel GPU time per token from GPU timestamps (diagnostic)
	$(BIN) bench --backend metal --model "$(MODEL)" --prompt "$(PROMPT)" --max-tokens 64 --ctx-size 2048 --profile $(ARGS)

# CAPTURE=<substring>: each matching case's last warm-up command buffer into
# .zig-cache/trace/kernels/<label>.gputrace.
CAPTURE_ENV = $(if $(CAPTURE),rm -rf .zig-cache/trace/kernels && mkdir -p .zig-cache/trace/kernels && MTL_CAPTURE_ENABLED=1 NUCLIS_CAPTURE="$(CAPTURE)")

bench-kernels: ## Achieved GB/s of each matvec kernel on model-shaped matrices, or ARGS="<ENCODING> [<shape substring>]" (no model)
	$(CAPTURE_ENV) $(ZIG) build bench-kernels $(METAL) $(if $(ARGS),-- $(ARGS))

bench-matvec-split: ## Split-K matvec GB/s on the row-poor shapes at 1/2/4/8 splits, or ARGS=<ENCODING> (no model)
	$(ZIG) build bench-matvec-split $(METAL) $(if $(ARGS),-- $(ARGS))

bench-matmul: ## Throughput of the batched prefill matmul on model shapes, 256 tokens or ARGS=<tokens> (no model)
	$(ZIG) build bench-matmul $(METAL) $(if $(ARGS),-- $(ARGS))

bench-matvec-rows: ## Multi-row matvec vs the 16x8 tile at 1-8 rows, or ARGS="<max rows> [head|frag|gemma|inkling]" (no model)
	$(CAPTURE_ENV) $(ZIG) build bench-matvec-rows $(METAL) $(if $(ARGS),-- $(ARGS))

bench-experts: ## GB/s of the gathered expert kernels on model shapes; prefill tiles over ARGS=<chunk> [encoding] (no model)
	$(ZIG) build bench-experts $(METAL) $(if $(ARGS),-- $(ARGS))

bench-attention: ## Prefill chunk attention, row-split vs register-reuse; ARGS="gemma [<case>]" for Gemma 4's shapes (no model)
	$(CAPTURE_ENV) $(ZIG) build bench-attention $(METAL) $(if $(ARGS),-- $(ARGS))

agent-eval: _build ## The agent's task list against the playground: make agent-eval VARIANT=name ARGS='--seeds 1,2'
	python3 scripts/app/agent-eval.py --variant $(VARIANT) $(ARGS)

playground: ## Generate the agent's scratch project under .zig-cache/playground/ and print its path
	python3 scripts/app/playground.py

api-check: _build ## nuclis serve's OpenAI-compatible routes against a real model (not a gate): make api-check ARGS='--model gemma-4-e4b-qat'
	python3 scripts/app/api-check.py --binary $(BIN) $(ARGS)

# The gates read .reference/ under the tree they run in, so a worktree links
# the main checkout's folder unless it has its own. Fetched, never committed.
link_reference = @[ -e .reference/$(1) ] || { mkdir -p .reference && ln -sfn "$(MAIN_ROOT)/.reference/$(1)" .reference/$(1); }

EVAL_DIR := $(MAIN_ROOT)/.reference/eval
EVAL_TEXT := $(EVAL_DIR)/wikitext-2-raw/wiki.test.raw
eval-corpus: ## Fetch wikitext-2-raw (the perplexity gates' text) into the main checkout's .reference/eval and check its SHA-256
	@mkdir -p $(EVAL_DIR)
	$(call link_reference,eval)
	@test -f $(EVAL_TEXT) || (curl -fsSL -o $(EVAL_DIR)/wikitext-2-raw-v1.zip \
	  https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && \
	  unzip -o -q $(EVAL_DIR)/wikitext-2-raw-v1.zip -d $(EVAL_DIR))
	@echo "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08  $(EVAL_TEXT)" | shasum -a 256 -c -

speech-corpus: ## Fetch the speech corpus into the main checkout's .reference/speech and check every clip's SHA-256
	@mkdir -p $(MAIN_ROOT)/.reference/speech
	$(call link_reference,speech)
	python3 scripts/fixtures/speech-corpus.py fetch

index: _build ## Write app/catalog.json, the index as data for the gate runner and the bench scripts
	$(BIN) __index > app/catalog.json

# The facts the generated blocks render from, collected with a Debug build in
# its own prefix so ./zig-out keeps this machine's binary.
DOCS_BIN := .zig-cache/docs-facts/bin/nuclis
docs-facts-bin:
	$(ZIG) build --prefix .zig-cache/docs-facts

docs-gen: docs-facts-bin ## Collect docs/facts.json from the code and rewrite every generated block in the documents
	python3 scripts/repo/docs-gen.py --facts $(DOCS_BIN)

docs-facts-check: docs-facts-bin ## docs/facts.json agrees with the code (a new flag, key, limit, or encoding needs make gen)
	python3 scripts/repo/docs-gen.py --check-facts $(DOCS_BIN)

docs-check: ## The documents hold: links, generated blocks, kinds, budgets (not part of check until the docs rewrite); ARGS='--move old=new'
	python3 scripts/repo/docs-check.py --self-test
	python3 scripts/repo/docs-gen.py --self-test
	python3 scripts/repo/docs-gen.py --check
	python3 scripts/repo/docs-check.py $(ARGS)

capture: ## Same as make trace MODE=capture
	@$(MAKE) --no-print-directory trace MODE=capture
