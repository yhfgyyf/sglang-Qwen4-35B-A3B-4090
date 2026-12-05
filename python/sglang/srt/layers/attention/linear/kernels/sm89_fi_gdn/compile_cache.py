# SPDX-License-Identifier: Apache-2.0
"""Self-contained CuTe-DSL compile cache for SM89 FlashInfer GDN kernels.

Decouples ``sm89_fi_gdn`` from internal FlashInfer private module paths so it
works uniformly across ``flashinfer-python >= 0.7.4`` (including ``0.7.6.post1``
and future releases) as long as ``nvidia-cutlass-dsl`` is installed.
"""
from __future__ import annotations

import warnings
from collections.abc import Hashable

import cutlass.cute as cute

_in_mem_compile_cache: dict = {}


class KeyedCompileMixin:
    def manual_cache_key(self, *attr_names):
        collected_attrs = tuple(
            (attr_name, getattr(self, attr_name)) for attr_name in attr_names
        )
        compile_key = (type(self).__mro__,) + collected_attrs
        hash(compile_key)
        setattr(self, "_KeyedCompileMixin_compile_key", compile_key)

    def _get_compile_key(self):
        compile_key = getattr(self, "_KeyedCompileMixin_compile_key", None)
        if compile_key is None:
            warnings.warn(
                f"{type(self).__name__} is using automatic DSL compile-cache key generation; "
                "call manual_cache_key(...) at the end of __init__ to avoid host launch overhead.",
                RuntimeWarning,
                stacklevel=2,
            )
            collected_attrs = tuple(
                (attr_name, attr_value)
                for attr_name, attr_value in sorted(self.__dict__.items())
                if not attr_name.startswith("_")
            )
            compile_key = (str(type(self).__mro__),) + tuple(collected_attrs)
            try:
                hash(compile_key)
            except TypeError:
                collected_attrs = tuple(
                    (attr_name, attr_value)
                    for attr_name, attr_value in collected_attrs
                    if isinstance(attr_value, Hashable)
                )
                compile_key = (str(type(self).__mro__),) + tuple(collected_attrs)
            setattr(self, "_KeyedCompileMixin_compile_key", compile_key)
        return compile_key


def _compile_options_key(options):
    if options is None:
        return None
    opts = options if isinstance(options, tuple) else (options,)
    return tuple((type(option), getattr(option, "value", option)) for option in opts)


def cached_compile(func, *args, compile_options=None, **kwargs):
    cache_key = (func._get_compile_key(), _compile_options_key(compile_options))
    compiled_fn = _in_mem_compile_cache.get(cache_key)
    if compiled_fn is None:
        compiled_fn = cute.compile[compile_options](func, *args, **kwargs)
        _in_mem_compile_cache[cache_key] = compiled_fn
    return compiled_fn


def get_cached_compile(func, compile_options=None):
    cache_key = (func._get_compile_key(), _compile_options_key(compile_options))
    return _in_mem_compile_cache.get(cache_key)
