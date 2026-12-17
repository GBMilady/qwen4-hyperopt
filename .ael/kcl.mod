[package]
name = "models"
edition = "v0.13.3"
version = "0.1.0"

[dependencies]
ael = { path = ".gen/ael" }
packs = { path = ".gen/packs" }

[ael]
# Repository-relative globs excluded from source indexing.
ignore = [
    "llama.cpp/**",
    ".cache/**",
    "build-baseline/**",
    ".qsa_cold/**",
    "references/**",
    "formalization/.lake/**",
]
