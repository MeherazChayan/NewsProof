"""Claude as an assessment provider. Same contract as the Cohere call in contextual.completion."""
import json

import anthropic

HOST = "api.anthropic.com"
URL = f"https://{HOST}/v1/messages"


def strict(schema):
    """Claude requires every object schema to reject unknown fields."""
    if isinstance(schema, list):
        return [strict(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: strict(v) for k, v in schema.items()}
    if out.get("type") == "object":
        out["additionalProperties"] = False
    return out


def client(settings):
    # The address is fixed here so an inherited ANTHROPIC_BASE_URL cannot redirect evidence or keys.
    # Without a key the SDK looks for a local `ant auth login` sign-in.
    return anthropic.Anthropic(api_key=settings.anthropic_api_key, base_url=f"https://{HOST}", timeout=180)


def _send(settings, usage, unavailable, **request):
    try:
        response = client(settings).messages.create(model=settings.assessment_model, max_tokens=16000, **request)
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
        raise unavailable("provider_auth_failed") from exc
    except anthropic.RateLimitError as exc:
        raise unavailable("provider_limit_reached") from exc
    except anthropic.APIStatusError as exc:
        if "credit balance" in str(exc):
            raise unavailable("provider_limit_reached") from exc
        raise unavailable(f"provider_error HTTP {exc.status_code} {str(exc)[:200]}") from exc
    except anthropic.APIConnectionError as exc:
        raise unavailable("provider_unreachable") from exc
    except (anthropic.AnthropicError, TypeError) as exc:  # no key and no local sign-in
        raise unavailable("provider_not_configured") from exc
    spent = response.usage
    tokens = {"input_tokens": spent.input_tokens, "output_tokens": spent.output_tokens}
    for name in ("cache_creation_input_tokens", "cache_read_input_tokens"):
        if isinstance(count := getattr(spent, name, None), int) and count:
            tokens[name] = count
    usage.append({"model": response.model, "tokens": tokens})
    return response


def turn(settings, system, tools, messages, usage, unavailable):
    """One step of a tool loop. The caller appends the returned content unchanged and never edits history."""
    response = _send(settings, usage, unavailable, system=system, tools=tools, messages=messages,
                     output_config={"effort": settings.claude_effort}, cache_control={"type": "ephemeral"})
    if response.stop_reason not in ("tool_use", "end_turn"):
        raise ValueError(f"Incomplete model response {response.stop_reason}")
    return response


def complete(settings, task, data, usage, schema, unavailable):
    response = _send(settings, usage, unavailable, system=task,
                     output_config={"effort": settings.claude_effort,
                                    "format": {"type": "json_schema", "schema": strict(schema)}},
                     messages=[{"role": "user", "content": json.dumps(data, ensure_ascii=False)}])
    # Refusals, cut-off text and schema failures are model failures. Never parse them.
    if response.stop_reason != "end_turn":
        raise ValueError(f"Incomplete model response {response.stop_reason}")
    return json.loads(next(b.text for b in reversed(response.content) if b.type == "text"))
