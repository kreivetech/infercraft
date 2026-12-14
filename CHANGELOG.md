# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-14

### Added

- Automatic chat template detection and injection in `run_inference` and `run_inference_streaming` for raw prompts via `chat_template::ensure_template` and `chat_template::has_template_tags`.
- Rustdoc documentation across public inference and chat template APIs for `docs.rs`.
- Unit tests covering empty system prompts, multi-turn history formatting, idempotent template injection, and prompt preparation.

### Fixed

- Fixed `run_inference_streaming` and `run_inference` passing raw prompts without model-specific chat template tags when `setup_generation` tokenizes with `add_special_tokens = false`.
- Fixed `chat_template::apply_template` emitting empty system blocks or extra leading newlines when `system` is empty.
- Prevented double-wrapping when callers pass prompts already formatted with chat template markers.
