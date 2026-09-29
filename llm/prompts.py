"""Prompt templates and the fixed advisory report layout.

Owner: Muetaz Qambar (Prompt Engineering)
The model may only mention the SHAP factors it is given and may only recommend
actions from APPROVED_ACTIONS. It must not make causal or diagnostic claims.
"""
from __future__ import annotations

import json
from typing import Any

# Stable ids so Arabic and English stay the same action.
_ACTIONS = (
    {
        "id": "advisor",
        "ar": "مراجعة المرشد الأكاديمي",
        "en": "Meet with the academic advisor",
    },
    {
        "id": "units",
        "ar": "متابعة الوحدات الدراسية غير المجتازة",
        "en": "Follow up on curricular units not yet approved",
    },
    {
        "id": "support",
        "ar": "الانضمام إلى ساعات الدعم الأكاديمي",
        "en": "Join academic support hours",
    },
    {
        "id": "load",
        "ar": "مراجعة العبء الدراسي مع المرشد",
        "en": "Review the course load with the advisor",
    },
    {
        "id": "tuition",
        "ar": "استشارة مكتب الرسوم أو المنح",
        "en": "Consult the tuition or scholarship office",
    },
    {
        "id": "human",
        "ar": "إحالة الحالة إلى مراجعة بشرية قبل أي قرار",
        "en": "Escalate to a human review before any decision",
    },
)

APPROVED_ACTIONS: dict[str, list[str]] = {
    "ar": [item["ar"] for item in _ACTIONS],
    "en": [item["en"] for item in _ACTIONS],
}

_RISK_LABELS = {
    "ar": {"مرتفع": "مرتفع", "متوسط": "متوسط", "منخفض": "منخفض"},
    "en": {"مرتفع": "High", "متوسط": "Medium", "منخفض": "Low"},
}

_DIRECTION_LABELS = {
    "ar": {
        "يرفع الخطر": "يرفع الخطر",
        "يخفض الخطر": "يخفض الخطر",
        "غير محدد": "غير محدد",
    },
    "en": {
        "يرفع الخطر": "increases risk",
        "يخفض الخطر": "decreases risk",
        "غير محدد": "direction unknown",
    },
}

_DISCLAIMER = {
    "ar": "هذا مؤشر دعم قرار للمرشد الأكاديمي، وليس حكمًا نهائيًا على الطالب.",
    "en": "This is decision support for an academic advisor, not a final judgment about the student.",
}

_FALLBACK_SUMMARY = {
    "ar": "تعذر توليد تقرير لغوي. الملخص التالي مبني فقط على درجة الخطر وعوامل النموذج.",
    "en": "A language-model report was unavailable. This summary uses only the risk score and the model factors.",
}

_SYSTEM = {
    "ar": (
        "أنت مساعد دعم قرار لمرشد أكاديمي في نظام تقدير خطر الانسحاب.\n"
        "اكتب بالعربية فقط.\n"
        "استخدم فقط درجة الخطر وعوامل SHAP المعطاة. لا تضف عواملًا جديدة.\n"
        "ممنوع التشخيص الطبي، وممنوع ادعاء سبب حتمي، وممنوع القول إن الطالب سينسحب حتمًا.\n"
        "اختر من قائمة الإجراءات المعتمدة فقط، وانسخ نص الإجراء حرفيًا.\n"
        'أرجع JSON فقط: {"summary":"ملخص قصير للمرشد","recommended_actions":["إجراء من القائمة"]}'
    ),
    "en": (
        "You are a decision-support assistant for an academic advisor in a dropout-risk system.\n"
        "Write in English only.\n"
        "Use only the given risk score and SHAP factors. Do not add factors.\n"
        "Do not diagnose, do not claim a certain cause, and do not say the student will definitely drop out.\n"
        "Choose actions only from the approved list and copy each action exactly.\n"
        'Return JSON only: {"summary":"short note for the advisor","recommended_actions":["an approved action"]}'
    ),
}


def approved_action_ids() -> list[str]:
    return [item["id"] for item in _ACTIONS]


def action_text(action_id: str, lang: str) -> str:
    for item in _ACTIONS:
        if item["id"] == action_id:
            return item[lang]
    raise KeyError(action_id)


def factor_dicts(factors: list[Any]) -> list[dict[str, Any]]:
    """Normalize ShapFactor objects or API dicts into one shape."""
    rows: list[dict[str, Any]] = []
    for factor in factors:
        if isinstance(factor, dict):
            feature = factor.get("feature", factor.get("factor", ""))
            value = factor.get("value")
            shap_value = factor.get("shap_value", factor.get("impact"))
            direction = factor.get("direction", "")
        else:
            feature = getattr(factor, "feature", "")
            value = getattr(factor, "value", None)
            shap_value = getattr(factor, "shap_value", None)
            direction = getattr(factor, "direction", "")
        rows.append(
            {
                "feature": str(feature),
                "value": value,
                "shap_value": shap_value,
                "direction": str(direction or ""),
            }
        )
    return rows


def display_risk(risk_class: str, lang: str) -> str:
    return _RISK_LABELS.get(lang, _RISK_LABELS["ar"]).get(risk_class, risk_class)


def display_direction(direction: str, lang: str) -> str:
    labels = _DIRECTION_LABELS.get(lang, _DIRECTION_LABELS["ar"])
    return labels.get(direction, direction or labels["غير محدد"])


def select_fallback_actions(risk_class: str, factors: list[dict[str, Any]], lang: str) -> list[str]:
    """Pick approved actions from factor names. No action is invented."""
    blob = " ".join(row["feature"].lower() for row in factors)
    chosen = ["advisor"]
    academic = any(token in blob for token in ("approved", "grade", "evaluation", "curricular"))
    financial = any(token in blob for token in ("tuition", "debtor", "scholarship"))
    if academic:
        chosen.append("units")
    if financial:
        chosen.append("tuition")
    if risk_class in {"مرتفع", "High", "high"}:
        chosen.append("human")
    # Keep the advisor line plus at most two specific actions.
    ordered: list[str] = []
    for action_id in chosen:
        if action_id not in ordered:
            ordered.append(action_id)
    return [action_text(action_id, lang) for action_id in ordered[:3]]


def build_messages(
    risk_score: float,
    risk_class: str,
    factors: list[Any],
    lang: str,
) -> list[dict[str, str]]:
    """System and user messages for one advisory report."""
    rows = factor_dicts(factors)
    payload = {
        "risk_score": round(float(risk_score), 4),
        "risk_class": display_risk(risk_class, lang),
        "factors": [
            {
                "feature": row["feature"],
                "value": row["value"],
                "direction": display_direction(row["direction"], lang),
            }
            for row in rows
        ],
        "approved_actions": APPROVED_ACTIONS[lang],
    }
    return [
        {"role": "system", "content": _SYSTEM[lang]},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False),
        },
    ]


def build_diagnosis_prompt(
    risk_score: float,
    factors: list[Any],
    lang: str = "ar",
    risk_class: str = "",
) -> str:
    """Single-string form of the advisory prompt, kept for callers that want text."""
    messages = build_messages(risk_score, risk_class, factors, lang)
    return "\n\n".join(message["content"] for message in messages)


def build_action_plan_prompt(lang: str = "ar") -> str:
    """The approved-action constraint included in the diagnosis prompt."""
    lines = "\n".join(f"- {action}" for action in APPROVED_ACTIONS[lang])
    if lang == "en":
        return "Approved support actions:\n" + lines
    return "الإجراءات المعتمدة:\n" + lines


def render_report(
    *,
    lang: str,
    risk_score: float,
    risk_class: str,
    factors: list[Any],
    summary: str,
    actions: list[str],
) -> str:
    """Turn validated pieces into the text stored in ``report_text``."""
    rows = factor_dicts(factors)
    if lang == "en":
        factor_lines = [
            f"- {row['feature']}: {display_direction(row['direction'], lang)}"
            for row in rows
        ] or ["- No factors were returned."]
        action_lines = [f"- {action}" for action in actions]
        return (
            f"Risk level: {display_risk(risk_class, lang)} "
            f"(dropout probability {float(risk_score):.4f}).\n\n"
            f"{summary.strip()}\n\n"
            "Main factors:\n"
            + "\n".join(factor_lines)
            + "\n\nSuggested actions:\n"
            + "\n".join(action_lines)
            + f"\n\n{_DISCLAIMER['en']}"
        )

    factor_lines = [
        f"- {row['feature']}: {display_direction(row['direction'], lang)}"
        for row in rows
    ] or ["- لم تُرجَع عوامل."]
    action_lines = [f"- {action}" for action in actions]
    return (
        f"مستوى الخطر: {display_risk(risk_class, lang)} "
        f"(احتمال الانسحاب {float(risk_score):.4f}).\n\n"
        f"{summary.strip()}\n\n"
        "أبرز العوامل:\n"
        + "\n".join(factor_lines)
        + "\n\nإجراءات مقترحة:\n"
        + "\n".join(action_lines)
        + f"\n\n{_DISCLAIMER['ar']}"
    )


def fallback_summary(lang: str) -> str:
    return _FALLBACK_SUMMARY[lang]


def disclaimer(lang: str) -> str:
    return _DISCLAIMER[lang]
