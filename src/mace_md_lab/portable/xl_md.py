"""Fixed-cell MACE dynamics with the three adapted Symmetrix-XL kernels."""

from contextlib import contextmanager
import gc
from hashlib import sha256
from importlib import import_module
from types import SimpleNamespace
import os
import re

from ..xl_product import install_xl_product, install_xl_r0
from ..xl_fixed_step import PreparedXL
from ..dynamics import ArrayVerlet


def setup_engine(args, spec, digest, species):
    from symmetrix import Symmetrix

    calc = Symmetrix(
        str(args.symmetrix_json),
        dtype="float64",
        execution_profile="speed",
        streamed_edges="direct",
        neighbor_skin=args.skin,
        kernel_launch_policy="static",
        dispersion=False,
    )
    modules = {
        "m1": install_xl_product(calc, args.product_dir, variant="upstream"),
        "r0": install_xl_r0(calc, args.product_dir, variant=spec.get("r0", "upstream")),
    }
    if args.m0_dir:
        modules["m0"] = install_xl_product(
            calc, args.m0_dir, variant="upstream", stage="m0"
        )
    if any(info["compact_sha256"] != digest for info in modules.values()):
        raise ValueError(
            "generated reference module and compact checkpoint hashes differ"
        )
    for specifier in spec.get("install", []):
        name = specifier["module"]
        if not re.fullmatch(r"mace_md_lab\.xl_[A-Za-z_0-9]+", name) or name in modules:
            raise ValueError(f"invalid or duplicate native installer {name}")
        config = specifier["config"]
        if "atomic_numbers" in config and sorted(config["atomic_numbers"]) != species:
            raise ValueError(
                f"{name} was qualified for a different set of atomic numbers"
            )
        meta = import_module(name).install_algorithm(calc, args.symmetrix_json, config)
        artifacts = meta if isinstance(meta, list) else [meta]
        if not artifacts or any(
            not isinstance(info, dict)
            or not info.get("cubin_sha256")
            or info.get("compact_sha256") != digest
            for info in artifacts
        ):
            raise ValueError(
                f"{name} did not attest the compiled module for this checkpoint"
            )
        modules[name] = meta
    if args.harmonic_storage is not None:
        calc.evaluator._set_harmonic_storage_policy(args.harmonic_storage, True)
        if calc.evaluator.harmonic_storage_policy != args.harmonic_storage:
            raise ValueError(f"native evaluator rejected {args.harmonic_storage}")
    if calc.execution_plan["selected_id"] != "mh0-direct-speed":
        raise ValueError(f"unexpected native plan {calc.execution_plan}")
    return calc, modules


@contextmanager
def cli_backend():
    """Release the CLI-owned Kokkos runtime after all XL evaluators are gone."""
    os.environ["SYMMETRIX_NEIGHBOR_BACKEND"] = "kokkos"
    from symmetrix import load_backend

    native = load_backend("cuda12-sm70")
    initialized_before = native._kokkos_is_initialized()
    try:
        yield
    finally:
        gc.collect()
        if (
            not initialized_before
            and native._kokkos_is_initialized()
            and native._kokkos_live_object_count() == 0
        ):
            native._finalize_kokkos()


def prepare(atoms, compact, artifacts, dt_fs):
    species = sorted(set(map(int, atoms.numbers)))
    args = SimpleNamespace(
        symmetrix_json=compact,
        skin=1.0,
        product_dir=artifacts,
        m0_dir=artifacts if species == [29] else None,
        harmonic_storage="y-only-direct-v1",
    )
    spec = {
        "install": [
            {
                "module": "mace_md_lab.xl_r0_algorithm",
                "config": {"directory": str(artifacts), "variant": "tilegrad"},
            },
            {
                "module": "mace_md_lab.xl_r1_algorithm",
                "config": {"directory": str(artifacts), "variant": "edgewarp8"},
            },
        ]
    }
    engine, _ = setup_engine(
        args, spec, sha256(compact.read_bytes()).hexdigest(), species
    )
    return ArrayVerlet(atoms, PreparedXL(atoms, engine, args.skin).evaluate, dt_fs)
