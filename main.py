"""
API de vérification mathématique (SymPy) pour workflow Dify.

Endpoint principal : POST /verify
En-tête requis      : X-API-Key (valeur de la variable d'environnement API_KEY)

Corps JSON accepté  :
  {"requetes": [ {...}, {...} ]}            (tableau JSON)
  ou {"requetes_json": "[{...}, {...}]"}    (tableau sérialisé en texte)

Chaque requête :
  id_question, operation, expression_python, variable, point_limite,
  resultat_eleve, confiance_lecture
Opérations : solve, diff, integrate, factor, expand, simplify, limit, equals, evaluate
"""
import ast
import hmac
import json
import multiprocessing as mp
import os
import re
from typing import Any

import sympy as sp
from fastapi import FastAPI, Header, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

API_KEY = os.environ.get("API_KEY", "")
TIMEOUT_S = float(os.environ.get("TIMEOUT_S", "8"))
MAX_REQUETES = 30
MAX_LEN = 300

app = FastAPI(title="Vérification mathématique")

# --------------------------------------------------------------------------
# Analyse sécurisée des expressions
# --------------------------------------------------------------------------
TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

# Seuls ces noms sont connus ; tout autre mot devient un simple symbole.
GLOBALS: dict[str, Any] = {
    "__builtins__": {},
    "Integer": sp.Integer,
    "Rational": sp.Rational,
    "Float": sp.Float,
    "Symbol": sp.Symbol,
    "Eq": sp.Eq,
    "sqrt": sp.sqrt,
    "root": sp.root,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "pi": sp.pi,
    "E": sp.E,
    "oo": sp.oo,
}

# Caractères autorisés : lettres, chiffres, opérateurs usuels, parenthèses.
# Pas de point hors nombres décimaux, pas de underscore, crochets ni guillemets.
ALLOWED_CHARS = re.compile(r"^[A-Za-z0-9+\-*/^().,=<>!\s]*$")
FORBIDDEN_DOT = re.compile(r"(?<!\d)\.|\.(?!\d)")


def clean(s: str) -> str:
    s = str(s).strip()
    s = (
        s.replace("−", "-")
        .replace("–", "-")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("√", "sqrt")
        .replace("π", "pi")
        .replace("≤", "<=")
        .replace("≥", ">=")
    )
    # virgule décimale française : 1,5 -> 1.5
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    return s


def check(s: str) -> str:
    s = clean(s)
    if not s:
        raise ValueError("expression vide")
    if len(s) > MAX_LEN:
        raise ValueError("expression trop longue")
    if not ALLOWED_CHARS.match(s):
        raise ValueError("caractères non autorisés")
    if FORBIDDEN_DOT.search(s):
        raise ValueError("notation non autorisée")
    if re.search(r"\*\*\s*\(?\s*\d{4,}", s):
        raise ValueError("exposant trop grand")
    return s


def parse(s: str, var: sp.Symbol, var_name: str) -> Any:
    s = check(s)
    local = {var_name: var}
    if var_name != "e":
        local["e"] = sp.E
    return parse_expr(
        s,
        local_dict=local,
        global_dict=dict(GLOBALS),
        transformations=TRANSFORMS,
    )


def parse_equation_or_expr(s: str, var: sp.Symbol, var_name: str) -> Any:
    """Gère 'a = b' (-> a - b), les inéquations et les expressions simples."""
    s = check(s)
    has_rel = bool(re.search(r"<=|>=|<|>", s))
    if not has_rel and "=" in s and "Eq(" not in s:
        parts = s.replace("==", "=").split("=")
        if len(parts) != 2:
            raise ValueError("équation mal formée")
        return parse(parts[0], var, var_name) - parse(parts[1], var, var_name)
    return parse(s, var, var_name)


# --------------------------------------------------------------------------
# Comparaison avec la réponse de l'élève
# --------------------------------------------------------------------------
def is_zero(expr: Any) -> bool:
    d = sp.simplify(expr)
    if d == 0:
        return True
    try:
        return bool(abs(sp.N(d)) < 1e-9) and not d.free_symbols
    except Exception:
        return False


def parse_student_set(txt: str, var: sp.Symbol, var_name: str) -> list:
    t = clean(txt).lower()
    t = re.sub(r"\b(ou|et)\b", "|", t)
    t = t.replace(";", "|").replace("{", "").replace("}", "")
    t = re.sub(r"^\s*s\s*=", "", t)
    values = []
    for part in t.split("|"):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            part = part.split("=")[-1]
        values.append(parse(part, var, var_name))
    return values


def compare_solve(sol: Any, student: str, var, var_name) -> str:
    if not isinstance(sol, sp.FiniteSet) and sol != sp.EmptySet:
        return "non_verifiable"
    ref = list(sol) if sol != sp.EmptySet else []
    try:
        st = parse_student_set(student, var, var_name)
    except Exception:
        return "non_verifiable"
    if len(ref) != len(st):
        return "incorrect"
    ref_sorted = sorted(ref, key=lambda v: float(sp.N(v)))
    st_sorted = sorted(st, key=lambda v: float(sp.N(v)))
    for a, b in zip(ref_sorted, st_sorted):
        if not is_zero(a - b):
            return "incorrect"
    return "correct"


# --------------------------------------------------------------------------
# Calcul d'une requête
# --------------------------------------------------------------------------
def compute(req: dict) -> dict:
    op = str(req.get("operation", "simplify")).lower().strip()
    expr_s = str(req.get("expression_python", "")).strip()
    var_name = (str(req.get("variable", "x")).strip() or "x")[:3]
    pt = str(req.get("point_limite", "") or "").strip()
    student = str(req.get("resultat_eleve", "") or "").strip()

    if not re.fullmatch(r"[A-Za-z]{1,3}", var_name):
        raise ValueError("nom de variable invalide")
    x = sp.Symbol(var_name, real=True)

    out: dict = {"operation": op}
    verdict = "pas_de_reponse_eleve" if not student else "non_verifiable"

    if op == "solve":
        f = parse_equation_or_expr(expr_s, x, var_name)
        if isinstance(f, sp.Equality):
            f = f.lhs - f.rhs
        sol = sp.solveset(f, x, sp.S.Reals)
        out["resultat"] = str(sol)
        out["resultat_latex"] = sp.latex(sol)
        if student:
            verdict = compare_solve(sol, student, x, var_name)

    elif op in ("diff", "integrate", "factor", "expand", "simplify", "equals", "evaluate", "limit"):
        f = parse(expr_s, x, var_name)

        if op == "diff":
            res = sp.diff(f, x)
        elif op == "integrate":
            if "," in pt:
                a, b = [parse(p, x, var_name) for p in pt.split(",", 1)]
                res = sp.integrate(f, (x, a, b))
            else:
                res = sp.integrate(f, x)
        elif op == "factor":
            res = sp.factor(f)
        elif op == "expand":
            res = sp.expand(f)
        elif op == "simplify" or op == "equals":
            res = sp.simplify(f)
        elif op == "evaluate":
            res = sp.N(f, 10) if f.free_symbols == set() else sp.simplify(f)
        else:  # limit
            direction = "+-"
            p = pt
            if len(p) > 1 and p[-1] in "+-" and not p.endswith("oo"):
                direction = p[-1]
                p = p[:-1]
            point = parse(p or "0", x, var_name)
            res = sp.limit(f, x, point, dir=direction)

        out["resultat"] = str(res)
        out["resultat_latex"] = sp.latex(res)

        if student:
            try:
                st = parse(student, x, var_name)
                if op == "integrate" and "," not in pt:
                    # primitive : on accepte toute constante additive
                    verdict = "correct" if is_zero(sp.diff(st, x) - f) else "incorrect"
                elif op in ("factor", "expand"):
                    same_value = is_zero(st - res)
                    in_form = (
                        (sp.expand(st) == st) if op == "expand" else (sp.factor(st) == st)
                    )
                    if not same_value:
                        verdict = "incorrect"
                    elif in_form:
                        verdict = "correct"
                    else:
                        verdict = "equivalent_mais_forme_non_demandee"
                elif op == "equals":
                    verdict = "correct" if is_zero(f - st) else "incorrect"
                else:
                    verdict = "correct" if is_zero(res - st) else "incorrect"
            except Exception:
                verdict = "non_verifiable"
    else:
        raise ValueError(f"opération inconnue : {op}")

    out["verdict_eleve"] = verdict
    return out


def _worker(q, req):
    try:
        q.put(("ok", compute(req)))
    except Exception as e:  # noqa: BLE001
        q.put(("err", f"{type(e).__name__}: {str(e)[:200]}"))


def run_with_timeout(req: dict) -> dict:
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(q, req))
    p.start()
    p.join(TIMEOUT_S)
    if p.is_alive():
        p.terminate()
        p.join()
        return {"statut": "delai_depasse", "message": "Calcul trop long, non vérifié."}
    try:
        kind, val = q.get(timeout=1)
    except Exception:  # noqa: BLE001
        return {"statut": "erreur", "message": "Aucun résultat renvoyé."}
    if kind == "ok":
        return {"statut": "ok", **val}
    return {"statut": "erreur", "message": val}


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
VERDICT_FR = {
    "correct": "réponse de l'élève CORRECTE",
    "incorrect": "réponse de l'élève INCORRECTE",
    "equivalent_mais_forme_non_demandee": "valeur correcte mais forme non demandée",
    "non_verifiable": "réponse de l'élève non vérifiable automatiquement",
    "pas_de_reponse_eleve": "",
}

MAX_BODY = 200_000


def _load_any(text: str):
    """Lit du JSON, ou à défaut un littéral Python (guillemets simples)."""
    text = text.strip().lstrip("\ufeff")
    try:
        return json.loads(text)
    except Exception:  # noqa: BLE001
        pass
    try:
        return ast.literal_eval(text)
    except Exception:  # noqa: BLE001
        return None


def extract_requetes(raw: bytes):
    """Accepte un tableau, {"requetes": ...}, {"requetes_json": "..."} et les
    corps encodés deux fois. Renvoie une liste de dict, ou None si illisible."""
    data: Any = _load_any(raw.decode("utf-8", errors="replace"))
    for _ in range(6):
        if isinstance(data, str):
            data = _load_any(data)
        elif isinstance(data, dict) and "requetes" in data:
            data = data["requetes"]
        elif isinstance(data, dict) and "requetes_json" in data:
            data = data["requetes_json"]
        else:
            break
    if isinstance(data, dict):
        data = [data]
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)][:MAX_REQUETES]
    return None


def process(reqs: list) -> dict:
    resultats = []
    lignes = []
    for r in reqs:
        qid = str(r.get("id_question", "Q?"))
        res = run_with_timeout(r)
        res["id_question"] = qid
        res["expression"] = str(r.get("expression_python", ""))[:MAX_LEN]
        resultats.append(res)

        if res["statut"] == "ok":
            ligne = f"- {qid} ({res['operation']} de `{res['expression']}`) : {res['resultat']}"
            v = VERDICT_FR.get(res.get("verdict_eleve", ""), "")
            if v:
                ligne += f" — {v}"
            if str(r.get("confiance_lecture", "")).lower() == "basse":
                ligne += " — ⚠️ lecture de la copie peu fiable"
        else:
            ligne = f"- {qid} : NON VÉRIFIÉ ({res.get('message', 'erreur')})"
        lignes.append(ligne)

    markdown = (
        "Vérification par calcul formel (SymPy) :\n" + "\n".join(lignes)
        if lignes
        else "Aucun calcul à vérifier."
    )
    return {"resultats": resultats, "resultats_certifies": markdown}


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/verify")
async def verify(request: Request, x_api_key: str = Header(default="")):
    if not API_KEY or not hmac.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Clé API invalide")

    raw = (await request.body())[:MAX_BODY]
    reqs = extract_requetes(raw)
    if reqs is None:
        debut = raw[:120].decode("utf-8", errors="replace")
        return {
            "resultats": [],
            "resultats_certifies": (
                "Calculs non vérifiés (requête illisible). "
                f"Content-Type reçu : {request.headers.get('content-type', '?')}. "
                f"Début du corps reçu : {debut}"
            ),
        }
    return await run_in_threadpool(process, reqs)
