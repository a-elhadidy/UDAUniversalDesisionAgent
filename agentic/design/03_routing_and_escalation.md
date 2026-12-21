# 3. Routing, Resolution and Escalation Logic

## 3.1 Ticket categories

| Category | Typical tickets | Default handler |
|---|---|---|
| `login_access` | can't log in, password reset, reset email not arriving | Knowledge Resolver |
| `subscription` | what's included, how to pause or cancel, my plan's status or quota | Knowledge Resolver (policy) / Account Ops (my plan) |
| `billing_refund` | refund, double charge, payment dispute | **Escalation** |
| `reservation` | book, cancel or list my reservations, QR code at the venue | Account Ops (my booking) / Knowledge Resolver (how-to) |
| `experience_info` | what's on, where, when, premium or not | Account Ops (`search_experiences`) / Knowledge Resolver |
| `account_status` | account blocked or suspended, change email | Escalation if the account is blocked, otherwise Knowledge Resolver |
| `technical_issue` | app crash, QR code not loading, bug | Knowledge Resolver (troubleshooting article), then escalation |
| `general_question` | anything covered by the FAQ | Knowledge Resolver |
| `small_talk` | greetings, thanks, goodbye, with no request | Clarify node (small-talk mode) |
| `other` | off-topic, impossible to understand | Clarify, then Escalation |

`needs_account_data` (from the classifier) decides between Knowledge Resolver and Account Ops when a category can go to either.

## 3.2 Decision flow

```mermaid
flowchart TD
    A[Classification + customer record] --> R1{Ticket already escalated?}
    R1 -->|yes| ESC[Escalation: acknowledge]
    R1 -->|no| R2{Customer is_blocked<br/>and issue needs account access?}
    R2 -->|yes| ESC2[Escalation: blocked_account]
    R2 -->|no| R3{billing_refund?}
    R3 -->|yes| ESC3[Escalation: refund_request]
    R3 -->|no| R4{Customer asked for a human?}
    R4 -->|yes| ESC4[Escalation: human_requested]
    R4 -->|no| R5{Sensitive, or 2nd failed answer?}
    R5 -->|yes| ESC5[Escalation: sensitive / repeat_failure]
    R5 -->|no| RS{small_talk?}
    RS -->|yes| ST[Clarify: small-talk reply]
    RS -->|no| R6{confidence < 0.7 or category other?}
    R6 -->|yes, clarifications < 2| CL[Clarify]
    R6 -->|yes, clarifications >= 2| ESC6[Escalation: unclear_request]
    R6 -->|no| R7{needs_account_data?}
    R7 -->|yes| AO[Account Operations Agent]
    R7 -->|no| KR[Knowledge Resolver Agent]
    AO --> G{Decision gate}
    KR --> G
    G -->|resolved or answered,<br/>confidence >= 0.7| OK[Reply + Memory Writer]
    G -->|needs_customer_info| ASK[Reply with question,<br/>status = awaiting_customer]
    G -->|cannot_resolve, tool error, placeholder<br/>or confidence < 0.7| ESC7[Escalation: cannot_resolve / low_confidence / tool_failure]
```

## 3.3 Routing policy (Supervisor)

Implemented in [agentic/agents/supervisor.py](../agents/supervisor.py). The rules are checked in order and the first match wins. Each rule is a small pure function, `rule(state) -> (node, reason) | None`, so it can be unit-tested without an LLM.

| # | Condition | Route | `route_reason` |
|---|---|---|---|
| 1 | `ticket_status == "escalated"` | escalate (acknowledge only) | `already_escalated` |
| 2 | `customer.is_blocked` and category in {login_access, account_status, reservation, subscription} | escalate | `blocked_account` |
| 3 | `category == "billing_refund"` | escalate | `refund_request` |
| 4 | `classification.requests_human` | escalate | `human_requested` |
| 5 | `classification.is_sensitive` (legal threat, safety, harassment) | escalate | `sensitive` |
| 6 | `previous_answer_failed` and this is the 2nd failure | escalate | `repeat_failure` |
| 7 | `category == "small_talk"` | clarify (small-talk reply) | `small_talk` |
| 8 | (`confidence < 0.7` or category `other`) and `clarification_count < 2` | clarify | `low_classification_confidence` |
| 9 | (`confidence < 0.7` or category `other`) and `clarification_count >= 2` | escalate | `unclear_request` |
| 10 | `needs_account_data` | account_ops | `account_specific` |
| 11 | anything else | knowledge | `knowledge_question` |

Why rule 2 exists: a blocked user cannot fix access through password reset, and the AI must not unblock accounts. The knowledge base's login article also says *"For persistent login issues, escalate to human support"*. It comes before rule 4 because, in testing, blocked customers saying "I can't get in" were sometimes also flagged as asking for a human. The more specific reason helps the human team more.

## 3.4 Confidence thresholds

| Signal | Source | Threshold | Below it |
|---|---|---|---|
| Classification confidence | Classifier self-assessment | 0.7 (vague messages scored 0.4–0.6 in testing, clear ones 0.9; 0.6 let "it doesn't work" through once) | Clarify (at most 2 times), then escalate |
| Retrieval relevance | top cosine similarity from `search_knowledge` | 0.35 (calibrated, see below) | Article not returned. If no search reached it, the Knowledge Resolver's answer is forced to `cannot_resolve` |
| Resolution confidence | resolver self-assessment | 0.7 (0.8 in keyword-fallback mode) | Escalate with `low_confidence` |

The decision gate ([decision_gate.py](../agents/decision_gate.py)) also escalates when a tool reported a system error (`tool_failure`), when the resolver returned `cannot_resolve`, and when the answer contains a template placeholder such as `[insert ...]`.

**Retrieval calibration** (text-embedding-3-small, 20 articles): questions covered by an article scored 0.32–0.66 (login 0.46, QR code 0.66, guest 0.43, "money back" 0.32). Uncovered ones scored 0.19–0.38 (weather 0.19, dog at an event 0.22, gift cards 0.25, parking 0.38). The ranges overlap, so retrieval is the recall filter (0.35), and the resolver prompt is the precision check ("if the articles don't answer this question, return cannot_resolve"). In testing, "Can I bring my dog to the samba night?" was escalated correctly.

All thresholds live in one config module ([agentic/config.py](../config.py)) so they can be tuned without touching the graph.

## 3.5 Urgency and priority

Escalation priority comes from the classification and the context:

| Priority | When |
|---|---|
| **P1** | `urgency == high` and (sentiment `angry`, or a blocked account with an active subscription) |
| **P2** | refund requests, blocked accounts, tool failures, sensitive content, repeat failures, or `urgency == high` |
| **P3** | everything else (unclear requests, low confidence on routine questions) |

Priority is computed in code (`assign_priority` in [escalation.py](../agents/escalation.py)), never by the LLM. The escalation reply quotes the response time that fits the case, from the knowledge base.

## 3.6 Ticket status lifecycle

```mermaid
stateDiagram-v2
    [*] --> open: ticket created by intake
    open --> in_progress: classified and routed
    in_progress --> awaiting_customer: clarify / needs info / confirm action
    awaiting_customer --> in_progress: customer replies
    in_progress --> resolved: confident resolution
    in_progress --> escalated: escalation rule or low confidence
    awaiting_customer --> escalated: 2 clarifications without progress
    resolved --> in_progress: customer reopens, says it did not work
    escalated --> escalated: customer adds info (acknowledged)
    resolved --> [*]
    escalated --> [*]: handled by human
```

A reply such as "that didn't work" on a resolved ticket reopens it. The classifier sees the previous resolution in its context, and the resolver is told that the earlier answer failed. A second failed resolution of the same issue escalates with `reason="repeat_failure"`.

## 3.7 Worked examples

| Ticket | Classification | Route | Outcome |
|---|---|---|---|
| "I can't log in to my CultPass account" (Bob, not blocked) | login_access, 0.9 | knowledge | Password-reset steps from the login article; status `resolved` |
| Same message from Alice (`is_blocked=true`) | login_access, 0.9 | escalate (rule 4) | P2 hand-off: "account is blocked"; customer is told a specialist will review |
| "What's included in my plan?" | subscription, needs_account_data, 0.85 | account_ops | Reads tier and quota, combines them with the benefits article |
| "Book me the Sunset Paddleboarding" | reservation, 0.9 | account_ops | Checks slots, quota and tier, asks to confirm, then books on "yes" |
| "I want my money back for last month" | billing_refund, 0.95 | escalate (rule 3) | P2 refund hand-off with the subscription details |
| "it doesn't work" | other, 0.3 | clarify | "Is it the app login, a booking, or something else?" |
| "Let me talk to a human" | any, `requests_human` | escalate (rule 2) | Hand-off summary built from the conversation so far |
| "Can I bring my dog to the samba night?" | experience_info, 0.9 | knowledge | Best article scores 0.22 (below 0.35), so `cannot_resolve`, escalated P3 (tested) |
