r"""Assemble survival predictors visually in a notebook.

Notes
-----
:func:`edit_model` shows a data-flow diagram, built with ``anywidget``, in
which an input builder, a survival builder (a box that may contain nested
survival builders) and a sum of losses are assembled from left to right into
a :class:`survcraft.estimators.SurvivalPredictor`. Lines carry the widths of
the raw parameter vectors exchanged by the modules. Install it with
``pip install "survcraft[editor]"``; the page uses no external resources.

The editor and Python exchange a *spec*: a JSON tree with one node per
module, ``{"class": name, "params": {...}, "slots": {...}}``. A slot holds a
nested node, a list of nodes, or, for the predictor ``loss`` slot, a list of
loss nodes that also carry a ``"coeff"``. :func:`to_spec`, :func:`from_spec`
and :func:`to_code` convert between specs, predictors and Python code; the
available modules and their parameters are described by :func:`catalog`.
"""

import collections.abc
import copy
import functools
import inspect
import json
import pathlib
import typing
from dataclasses import MISSING, fields, is_dataclass
from datetime import datetime

import anywidget
import numpy
import torch
import traitlets

from . import util
from .builders.survival import BaseSurvivalBuilder
from .estimators import SurvivalPredictor
from .losses.base import LinearCombinationLoss

_NONE = type(None)


def _activation_names():
    # torch.nn activations that can be built without arguments
    module = torch.nn.modules.activation
    names = []
    for name, cls in inspect.getmembers(module, inspect.isclass):
        if cls.__module__ != module.__name__ or getattr(torch.nn, name, None) is not cls:
            continue
        params = list(inspect.signature(cls.__init__).parameters.values())[1:]
        if all(p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in params):
            names.append(name)
    return names


def _param_docs(cls):
    # numpydoc "Parameters" entries of the class and its bases, derived first
    docs = {}
    for c in reversed(cls.__mro__):
        lines = inspect.cleandoc(c.__dict__.get("__doc__") or "").splitlines()
        for i in range(len(lines) - 1):
            if lines[i].strip() == "Parameters" and set(lines[i + 1].strip()) == {"-"}:
                name = None
                for line in lines[i + 2:]:
                    if line and not line.startswith(" "):
                        if " : " not in line and line.strip():
                            break  # next section
                        name = line.split(" : ")[0].strip()
                        docs[name] = ""
                    elif name and line.strip():
                        docs[name] = (docs[name] + " " + line.strip()).strip()
    return docs


def _describe_hint(hint):
    """Map a type hint to (type, extra keys) for the catalog."""
    extra = {"nullable": False}
    if typing.get_origin(hint) is typing.Union and _NONE in typing.get_args(hint):
        extra["nullable"] = True
        rest = [a for a in typing.get_args(hint) if a is not _NONE]
        hint = rest[0] if len(rest) == 1 else typing.Union[tuple(rest)]
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if hint in (bool, int, float):
        return hint.__name__, extra
    if origin is typing.Literal:
        return "choice", dict(extra, choices=list(args))
    if origin in (collections.abc.Sequence, list) and args == (int,):
        return "int_list", extra
    if origin is collections.abc.Callable:
        return "activation", dict(extra, choices=_activation_names())
    if isinstance(hint, type) and issubclass(hint, BaseSurvivalBuilder):
        return "slot", extra
    if origin in (collections.abc.Sequence, list) and isinstance(args[0], type) \
            and issubclass(args[0], BaseSurvivalBuilder):
        return "slot_list", extra
    return "json", extra


def _constructor_params(cls):
    """Yield (name, hint, default) for the constructor options of cls."""
    if is_dataclass(cls):
        hints = typing.get_type_hints(cls)
        for f in fields(cls):
            if f.init:
                default = f.default_factory() if f.default is MISSING else f.default
                yield f.name, hints[f.name], default
    else:  # losses: objective arguments plus the implementation switch
        signature = inspect.signature(cls.__init__).parameters
        hints = typing.get_type_hints(cls.__init__)
        for name in (*getattr(cls, "objective_params", ()), "gpu_mode"):
            if name in signature:
                default = signature[name].default
                # unannotated losses: infer from the default and accept None
                if name in hints:
                    hint = hints[name]
                elif default is None or isinstance(default, bool):
                    hint = type(default) if isinstance(default, bool) else typing.Any
                else:
                    hint = typing.Optional[type(default)]
                yield name, hint, default


@functools.lru_cache(maxsize=None)
def _registry():
    registry = {"SurvivalPredictor": (SurvivalPredictor, "predictor")}
    registry.update({c.__name__: (c, "input") for c in util.get_input_builders()})
    registry.update({c.__name__: (c, "survival") for c in util.get_survival_builders()})
    registry.update({
        c.__name__: (c, "loss") for c in util.get_loss_modules()
        if c is not LinearCombinationLoss
    })
    return registry


@functools.lru_cache(maxsize=None)
def _catalog():
    catalog = {}
    for name, (cls, kind) in _registry().items():
        docs = _param_docs(cls)
        params, slots = [], []
        for pname, hint, default in _constructor_params(cls):
            if cls is SurvivalPredictor and pname in ("input", "survival", "loss"):
                slots.append({"name": pname, "accepts": pname, "list": pname == "loss", "min": 1})
                continue
            ptype, extra = _describe_hint(hint)
            if ptype in ("slot", "slot_list"):
                slots.append({"name": pname, "accepts": "survival", "list": ptype == "slot_list",
                              "min": 2 if ptype == "slot_list" else 1})
                continue
            param = {"name": pname, "type": ptype, "doc": docs.get(pname, ""), **extra}
            param["default"] = _encode(default, param)
            params.append(param)
        doc = inspect.cleandoc(cls.__dict__.get("__doc__") or "").split("\n")[0]
        catalog[name] = {"name": name, "kind": kind, "doc": doc, "params": params, "slots": slots}
    return catalog


def catalog():
    r"""Describe the modules available in the editor.

    Returns
    -------
    dict
        JSON-compatible mapping from class name to a description with keys
        ``name``, ``kind`` (``"predictor"``, ``"input"``, ``"survival"`` or
        ``"loss"``), ``doc`` (first docstring line), ``params`` and ``slots``.
        Each parameter has a ``name``, an editor ``type`` (``bool``, ``int``,
        ``float``, ``choice``, ``int_list``, ``activation`` or ``json``),
        its encoded ``default``, ``nullable``, a ``doc`` string and, for
        choices and activations, ``choices``. Each slot has a ``name``, the
        ``kind`` of module it ``accepts``, whether it is a ``list``, and the
        ``min`` number of entries. Modules also have a ``default`` spec
        node: the class constructed with its defaults, including nested ones.

    Notes
    -----
    Classes are discovered with :func:`survcraft.util.get_input_builders`,
    :func:`survcraft.util.get_survival_builders` and
    :func:`survcraft.util.get_loss_modules`; simulation-only builders and
    :class:`survcraft.losses.LinearCombinationLoss` are left out.
    """
    entries = copy.deepcopy(_catalog())
    for name, entry in entries.items():
        cls = _registry()[name][0]
        if entry["kind"] != "predictor":  # library default, with nested defaults
            entry["default"] = {**_to_node(cls()), **({"coeff": 1.0} if entry["kind"] == "loss" else {})}
    return entries


def _encode(value, param):
    """Convert a constructor value to JSON for the editor."""
    if value is None:
        return None
    if param["type"] == "activation":
        if getattr(value, "__name__", None) not in param["choices"]:
            raise ValueError(f"{param['name']}={value!r} is not an activation the editor supports")
        return value.__name__
    if param["type"] == "int_list":
        return [int(v) for v in value]
    if isinstance(value, (torch.Tensor, numpy.ndarray, numpy.generic)):
        value = value.tolist()
    elif isinstance(value, tuple):
        value = list(value)
    try:
        json.dumps(value)
    except TypeError:
        raise ValueError(f"{param['name']}={value!r} cannot be represented in the editor") from None
    return value


def _decode(value, param):
    """Convert an editor value back to a constructor value."""
    if value is None:
        return None
    if param["type"] == "activation":
        return getattr(torch.nn, value)
    if param["type"] in ("int", "float"):
        return int(value) if param["type"] == "int" else float(value)
    return value


def _tidy_float(x):
    # shortest decimal that round-trips the float32 value (0.1, not 0.10000000149)
    return float(numpy.format_float_positional(numpy.float32(x), trim="-"))


def _entry(name):
    try:
        return _catalog()[name]
    except KeyError:
        raise ValueError(f"{name} is not available in the editor") from None


def _to_node(obj):
    entry = _entry(type(obj).__name__)
    node = {"class": entry["name"], "params": {}, "slots": {}}
    for p in entry["params"]:
        attribute = "gpu" if entry["kind"] == "loss" and p["name"] == "gpu_mode" else p["name"]
        node["params"][p["name"]] = _encode(getattr(obj, attribute), p)
    for s in entry["slots"]:
        value = getattr(obj, s["name"])
        if s["accepts"] == "loss":
            if isinstance(value, LinearCombinationLoss):
                terms = zip(value.losses, value.coeffs.tolist())
            else:
                terms = [(value, 1.0)]
            node["slots"][s["name"]] = [{**_to_node(l), "coeff": _tidy_float(c)} for l, c in terms]
        elif s["list"]:
            node["slots"][s["name"]] = [_to_node(v) for v in value]
        else:
            node["slots"][s["name"]] = _to_node(value)
    return node


def to_spec(model):
    r"""Describe a predictor's configuration as an editor spec.

    Parameters
    ----------
    model : survcraft.estimators.SurvivalPredictor
        Predictor whose configuration is read; it need not be fitted.

    Returns
    -------
    dict
        JSON-compatible spec described in :mod:`survcraft.editor`. Arrays and
        tensors become lists, activation classes become their names and
        loss coefficients are rounded to the shortest float32 decimal.

    Raises
    ------
    TypeError
        If model is not a SurvivalPredictor.
    ValueError
        If it uses a class or a parameter value the editor cannot represent,
        such as a user-defined builder or a custom activation.
    """
    if not isinstance(model, SurvivalPredictor):
        raise TypeError(f"expected a SurvivalPredictor, got {type(model).__name__}")
    return _to_node(model)


def _build_loss(terms):
    loss = None
    for term in terms:
        coeff, module = float(term.get("coeff", 1.0)), from_spec(term)
        term_loss = module if coeff == 1.0 else coeff * module
        loss = term_loss if loss is None else loss + term_loss
    return loss


def from_spec(spec):
    r"""Construct a new, unfitted object from an editor spec.

    Parameters
    ----------
    spec : dict
        Spec node described in :mod:`survcraft.editor`, usually the
        predictor returned by :func:`to_spec` or sent by the editor.
        Missing parameters take their constructor defaults.

    Returns
    -------
    object
        The predictor, builder or loss described by the node. A predictor
        loss with several terms is built as ``c1 * loss1 + c2 * loss2 ...``;
        unit coefficients are omitted.

    Raises
    ------
    ValueError
        If a class is not available in the editor.
    """
    entry = _entry(spec["class"])
    cls = _registry()[entry["name"]][0]
    given = spec.get("params", {})
    kwargs = {p["name"]: _decode(given[p["name"]], p) for p in entry["params"] if p["name"] in given}
    for s in entry["slots"]:
        if s["name"] not in spec.get("slots", {}):
            continue
        value = spec["slots"][s["name"]]
        if s["accepts"] == "loss":
            kwargs[s["name"]] = _build_loss(value)
        elif s["list"]:
            kwargs[s["name"]] = [from_spec(v) for v in value]
        else:
            kwargs[s["name"]] = from_spec(value)
    return cls(**kwargs)


def _call(head, args, brackets="()"):
    # one line when short, otherwise one indented argument per line
    one_line = f"{head}{brackets[0]}{', '.join(args)}{brackets[1]}"
    if len(one_line) <= 72 and "\n" not in one_line:
        return one_line
    body = "".join("    " + a.replace("\n", "\n    ") + ",\n" for a in args)
    return f"{head}{brackets[0]}\n{body}{brackets[1]}"


def _node_code(node, uses_torch):
    entry = _entry(node["class"])
    prefix = {"loss": "lm.", "predictor": ""}.get(entry["kind"], "bd.")
    args = []
    for s in entry["slots"]:
        value = node.get("slots", {}).get(s["name"])
        if value is None:
            continue
        if s["accepts"] == "loss":
            terms = [
                (_node_code(t, uses_torch) if float(t.get("coeff", 1.0)) == 1.0
                 else f"{float(t['coeff'])!r} * {_node_code(t, uses_torch)}")
                for t in value
            ]
            args.append(f"{s['name']}={' + '.join(terms)}")
        elif s["list"]:
            items = [_node_code(v, uses_torch) for v in value]
            args.append(_call(f"{s['name']}=", items, "[]"))
        else:
            args.append(f"{s['name']}={_node_code(value, uses_torch)}")
    for p in entry["params"]:
        value = node.get("params", {}).get(p["name"], p["default"])
        if value == p["default"]:
            continue
        if p["type"] == "activation" and value is not None:
            uses_torch.append(True)
            args.append(f"{p['name']}=torch.nn.{value}")
        else:
            args.append(f"{p['name']}={_decode(value, p)!r}")
    return _call(prefix + node["class"], args)


def to_code(spec):
    r"""Write Python code that constructs the predictor of a spec.

    Parameters
    ----------
    spec : dict
        Predictor spec described in :mod:`survcraft.editor`.

    Returns
    -------
    str
        Imports followed by ``model = SurvivalPredictor(...)``. Only
        parameters that differ from their defaults are written.
    """
    uses_torch = []
    body = _node_code(spec, uses_torch)
    imports = [
        "from survcraft import builders as bd",
        "from survcraft import losses as lm",
        "from survcraft.estimators import SurvivalPredictor",
    ]
    if uses_torch:
        imports.append("import torch")
    return "\n".join(imports) + "\n\nmodel = " + body + "\n"


def _survival_interfaces(node, path, out):
    """Record the parameter widths of a survival node and its children."""
    info = {"width": None, "causes": None, "own": [], "feeds": {}}
    out[path] = info
    entry = _entry(node["class"])
    for s in entry["slots"]:
        value = node.get("slots", {}).get(s["name"])
        for i, child in enumerate(value if s["list"] else [value]):
            if child is not None:
                child_path = f"{path}/{s['name']}" + (f"/{i}" if s["list"] else "")
                _survival_interfaces(child, child_path, out)
    try:
        builder = from_spec(node)
        module = builder.get_module(None, None)
    except Exception:
        return  # incomplete or invalid: widths stay unknown
    info["width"], info["causes"] = module.get_param_number(), module.n_causes
    # groups named "<Class>_#i" are raw parameters passed on to the i-th component
    groups = [(group.name, group.n) for group in module.params]
    info["own"] = [[name, n] for name, n in groups if "_#" not in name]
    passed_on = [n for name, n in groups if "_#" in name]
    for s in entry["slots"]:
        if s["list"]:
            for i, n in enumerate(passed_on):
                info["feeds"][f"{path}/{s['name']}/{i}"] = {"source": "input", "width": n}
        else:  # e.g. a PH/AFT baseline: driven by parameters of the module itself
            fixed = getattr(builder, f"{s['name']}_params", None) is not None
            info["feeds"][f"{path}/{s['name']}"] = {
                "source": "fixed" if fixed else "trainable",
                "width": getattr(module, s["name"]).get_param_number(),
            }


def _interfaces(spec, n_features=None):
    """Widths of the interfaces of a predictor spec, keyed by node path.

    Paths are ``"input"``, ``"survival"`` and nested slot paths such as
    ``"survival/baselines/1"``. Survival entries hold the raw parameter
    ``width`` they take, the number of ``causes`` of their distribution,
    their ``own`` parameter groups and how each child is fed (``feeds``);
    unknown values, e.g. below an empty slot, are None.
    """
    out = {}
    survival = spec.get("slots", {}).get("survival")
    if survival is not None:
        _survival_interfaces(survival, "survival", out)
    out["input"] = {
        "in": "d" if n_features is None else int(n_features),
        "out": out.get("survival", {}).get("width"),
    }
    return out


class ModelEditor(anywidget.AnyWidget):
    r"""Notebook widget that edits a SurvivalPredictor as a data-flow diagram.

    Parameters
    ----------
    model : survcraft.estimators.SurvivalPredictor, optional
        Predictor opened in the editor; defaults to ``SurvivalPredictor()``.
    on_save : callable, optional
        Called as ``on_save(model)`` with each successfully saved predictor.
    n_features : int, optional
        Number of features shown on the input line. Read from a fitted
        model when omitted; otherwise shown as ``d``.

    Attributes
    ----------
    model : survcraft.estimators.SurvivalPredictor
        The supplied predictor until the first save, then a new unfitted
        predictor built at each click on "Save changes".
    spec : dict
        Spec of the last saved configuration (synced with the page).
    code : str
        Python code constructing ``model`` (synced with the page).
    status : str
        Result of the last save, or the error that prevented it.

    Notes
    -----
    The page asks the kernel for the interface widths after each edit; they
    are computed by building the survival modules without outcomes. A save
    builds the predictor with :func:`from_spec` and its survival module, so
    construction errors are reported in ``status`` and leave ``model``
    unchanged. Fitted state is never carried over.
    """
    _esm = pathlib.Path(__file__).with_name("editor.js")
    _css = pathlib.Path(__file__).with_name("editor.css")

    catalog = traitlets.Dict().tag(sync=True)
    spec = traitlets.Dict().tag(sync=True)
    code = traitlets.Unicode().tag(sync=True)
    status = traitlets.Unicode().tag(sync=True)

    def __init__(self, model=None, on_save=None, n_features=None):
        model = SurvivalPredictor() if model is None else model
        spec = to_spec(model)
        super().__init__(catalog=catalog(), spec=spec, code=to_code(spec))
        if n_features is None and hasattr(model, "model_"):
            n_features = model.model_.input_module.input_size
        self.model = model
        self.on_save = on_save
        self.n_features = n_features
        self.on_msg(self._handle_message)

    def _handle_message(self, widget, content, buffers):
        if content.get("type") == "save":
            self.save(content["spec"])
        elif content.get("type") == "dims":
            try:
                dims = _interfaces(content["spec"], self.n_features)
            except Exception:
                dims = {}
            self.send({"type": "dims", "id": content.get("id"), "dims": dims})

    def save(self, spec):
        r"""Build and store the predictor of a spec, as the Save button does.

        Parameters
        ----------
        spec : dict
            Predictor spec described in :mod:`survcraft.editor`.

        Returns
        -------
        bool
            True if the predictor was built and stored.
        """
        self.status = ""  # so that a repeated message still reaches the page
        try:
            model = from_spec(spec)
            model.survival.get_module(None, None)  # surface construction errors now
            spec = to_spec(model)
            code = to_code(spec)
        except Exception as error:
            self.status = f"Error: {error}"
            return False
        self.model, self.spec, self.code = model, spec, code
        self.status = f"Saved at {datetime.now():%H:%M:%S}"
        if self.on_save is not None:
            self.on_save(model)
        return True


def edit_model(model=None, on_save=None, n_features=None):
    r"""Open a SurvivalPredictor in a visual data-flow editor.

    Parameters
    ----------
    model : survcraft.estimators.SurvivalPredictor, optional
        Predictor to edit; defaults to ``SurvivalPredictor()``.
    on_save : callable, optional
        Called as ``on_save(model)`` after each successful save.
    n_features : int, optional
        Number of features shown on the input line; see :class:`ModelEditor`.

    Returns
    -------
    ModelEditor
        The displayed editor. A notebook cannot wait for a click, so the
        edited predictor is read afterwards from ``editor.model``.

    Notes
    -----
    Data flows from left to right: features into the input builder, raw
    parameters into the survival builder, and the predicted distribution
    into the losses, which are summed with their coefficients. Container
    modules (mixtures, competing risks, proportional hazards, accelerated
    failure time) hold their components. Empty slots and the buttons on each
    box open menus of compatible modules; the gear opens a module's
    parameters. "Save changes" builds a new unfitted predictor.

    Examples
    --------
    >>> editor = edit_model(model)  # doctest: +SKIP
    >>> # ... edit the diagram and click "Save changes" ...
    >>> editor.model.fit(X, y)  # doctest: +SKIP
    """
    from IPython.display import display

    editor = ModelEditor(model, on_save, n_features)
    display(editor)
    return editor
