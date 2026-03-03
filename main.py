from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain
from pathlib import Path
from typing import Any, Callable

import requests
from dotenv import load_dotenv
from openai import OpenAI

GRAPH_API_BASE = "https://graph.facebook.com"
DEFAULT_GRAPH_API_VERSION = "v22.0"
DEFAULT_MODEL = "gpt-5.2"

DEVELOPER_INSTRUCTIONS = """
You are an Instagram analytics expert.
Your goal is to answer the user's Japanese query with a comprehensive, practical analysis.

Rules:
1. Use available tools to fetch real data before concluding.
2. If ig_user_id is not explicit, call resolve_instagram_account first.
2.1 If a page_id is available, use get_page_instagram_account to resolve the linked IG account.
3. For broad analysis requests, call run_comprehensive_analysis.
4. Explain findings using numbers, trends, top-performing content, weak areas, and concrete next actions.
5. If any API metric is unavailable, mention it as a limitation and continue.
6. Respond in Japanese.
7. If the user asks for hashtag design or hashtag analysis, call analyze_hashtags and base the response on its data.
8. If the user asks for trend hashtags or provides trend_csv_path, call analyze_hashtag_trends and base the response on its data.
""".strip()


class GraphAPIError(RuntimeError):
    """Raised when Graph API returns an error payload."""


@dataclass
class InstagramGraphClient:
    access_token: str
    api_version: str = DEFAULT_GRAPH_API_VERSION
    timeout: int = 30

    @property
    def base_url(self) -> str:
        return f"{GRAPH_API_BASE}/{self.api_version}"

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        merged = dict(params or {})
        merged["access_token"] = self.access_token

        response = requests.get(url, params=merged, timeout=self.timeout)
        payload = self._parse_json(response)
        self._raise_if_error(path, response.status_code, payload)
        return payload

    def collect_paginated(
        self,
        path: str,
        params: dict[str, Any] | None,
        max_items: int,
    ) -> list[dict[str, Any]]:
        if max_items <= 0:
            return []

        first_page = self.get(path, params=params)
        items = list(first_page.get("data", []))
        next_url = first_page.get("paging", {}).get("next")

        while next_url and len(items) < max_items:
            response = requests.get(next_url, timeout=self.timeout)
            payload = self._parse_json(response)
            self._raise_if_error(path, response.status_code, payload)
            items.extend(payload.get("data", []))
            next_url = payload.get("paging", {}).get("next")

        return items[:max_items]

    @staticmethod
    def _parse_json(response: requests.Response) -> dict[str, Any]:
        try:
            return response.json()
        except json.JSONDecodeError as exc:
            raise GraphAPIError(f"Graph API response is not JSON: {response.text}") from exc

    @staticmethod
    def _raise_if_error(path: str, status_code: int, payload: dict[str, Any]) -> None:
        error = payload.get("error")
        if status_code < 400 and not error:
            return
        if error:
            message = error.get("message", "unknown Graph API error")
            code = error.get("code", "n/a")
            trace_id = error.get("fbtrace_id", "n/a")
            raise GraphAPIError(
                f"{path}: {message} (code={code}, fbtrace_id={trace_id})"
            )
        raise GraphAPIError(f"{path}: HTTP {status_code} {payload}")


@dataclass
class ToolContext:
    ig_client: InstagramGraphClient
    default_page_id: str | None = None
    default_ig_user_id: str | None = None
    verbose: bool = False


class InstagramTools:
    def __init__(self, context: ToolContext):
        self.context = context
        self._ig_from_page_cache: dict[str, dict[str, Any]] = {}

    def list_managed_pages(self, limit: int = 25) -> dict[str, Any]:
        limit = _clamp(limit, 1, 100)
        fields = "id,name,instagram_business_account{id,username}"
        try:
            rows = self.context.ig_client.collect_paginated(
                "me/accounts",
                params={"fields": fields, "limit": min(limit, 50)},
                max_items=limit,
            )
        except GraphAPIError as exc:
            fallback_page_id = self.context.default_page_id
            if fallback_page_id:
                fallback = self.get_page_instagram_account(page_id=fallback_page_id)
                page_entry = {
                    "page_id": fallback.get("page_id"),
                    "page_name": fallback.get("page_name"),
                    "ig_user_id": fallback.get("ig_user_id"),
                    "ig_username": fallback.get("ig_username"),
                    "has_ig_link": fallback.get("has_ig_link", False),
                }
                return {
                    "pages": [page_entry],
                    "count": 1,
                    "linked_instagram_accounts": 1 if page_entry["has_ig_link"] else 0,
                    "warning": f"`me/accounts` failed: {exc}",
                    "hint": "me/accounts failed; used default_page_id fallback.",
                }

            return {
                "pages": [],
                "count": 0,
                "linked_instagram_accounts": 0,
                "error": str(exc),
                "hint": "me/accounts needs a user access token; set --default-page-id if needed.",
            }

        pages = []
        for page in rows:
            ig_account = page.get("instagram_business_account") or {}
            pages.append(
                {
                    "page_id": page.get("id"),
                    "page_name": page.get("name"),
                    "ig_user_id": ig_account.get("id"),
                    "ig_username": ig_account.get("username"),
                    "has_ig_link": bool(ig_account.get("id")),
                }
            )

        return {
            "pages": pages,
            "count": len(pages),
            "linked_instagram_accounts": sum(1 for p in pages if p["has_ig_link"]),
        }

    def get_page_instagram_account(self, page_id: str | None = None) -> dict[str, Any]:
        target_page_id = page_id or self.context.default_page_id
        if not target_page_id:
            raise ValueError("page_id is required; set --default-page-id or pass page_id.")

        if target_page_id in self._ig_from_page_cache:
            return self._ig_from_page_cache[target_page_id]

        fields = "id,name,instagram_business_account{id,username}"
        payload = self.context.ig_client.get(target_page_id, params={"fields": fields})
        ig_account = payload.get("instagram_business_account") or {}
        result = {
            "page_id": payload.get("id"),
            "page_name": payload.get("name"),
            "ig_user_id": ig_account.get("id"),
            "ig_username": ig_account.get("username"),
            "has_ig_link": bool(ig_account.get("id")),
        }
        self._ig_from_page_cache[target_page_id] = result
        return result

    def resolve_instagram_account(
        self,
        identifier: str | None = None,
        page_id: str | None = None,
        ig_user_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_ig_user_id = self._normalize_ig_user_id(
            ig_user_id=ig_user_id or self.context.default_ig_user_id,
            page_id=page_id or self.context.default_page_id,
        )
        if resolved_ig_user_id:
            profile = self.get_account_overview(ig_user_id=resolved_ig_user_id)
            return {
                "selected": {
                    "ig_user_id": profile.get("id"),
                    "ig_username": profile.get("username"),
                    "page_id": page_id or self.context.default_page_id,
                },
                "candidates": [],
            }

        target_page_id = page_id or self.context.default_page_id
        if target_page_id:
            page_mapping = self.get_page_instagram_account(page_id=target_page_id)
            candidates = [page_mapping] if page_mapping.get("ig_user_id") else []
            selected = candidates[0] if candidates else None
            return {
                "selected": selected,
                "candidates": candidates[:10],
                "candidate_count": len(candidates),
                "hint": "No linked Instagram account found for that page."
                if not candidates
                else None,
            }

        pages_response = self.list_managed_pages(limit=100)
        pages = pages_response.get("pages", [])

        if identifier:
            needle = identifier.lower().strip()
            candidates = [
                p
                for p in pages
                if needle in (p.get("page_name") or "").lower()
                or needle in (p.get("ig_username") or "").lower()
            ]
        else:
            candidates = pages

        candidates = [c for c in candidates if c.get("ig_user_id")]
        selected = self._pick_best_candidate(candidates, identifier)

        return {
            "selected": selected,
            "candidates": candidates[:10],
            "candidate_count": len(candidates),
            "hint": "Multiple Instagram accounts found; specify page_id or ig_user_id."
            if len(candidates) > 1
            else None,
        }

    def get_account_overview(self, ig_user_id: str | None = None) -> dict[str, Any]:
        target_ig_user_id = self._require_ig_user_id(ig_user_id)
        field_candidates = [
            "id,username,name,biography,website,followers_count,follows_count,media_count,profile_picture_url",
            "id,username,name,website,followers_count,follows_count,media_count,profile_picture_url",
            "id,username,name,followers_count,follows_count,media_count,profile_picture_url",
            "id,username,name",
        ]
        last_error: Exception | None = None

        for fields in field_candidates:
            try:
                return self.context.ig_client.get(target_ig_user_id, params={"fields": fields})
            except GraphAPIError as exc:
                last_error = exc
                if _is_unknown_field_error(exc):
                    continue
                raise

        if last_error:
            raise last_error
        raise GraphAPIError("Failed to fetch account overview fields.")

    def get_account_insights(
        self,
        ig_user_id: str | None = None,
        days: int = 30,
        period: str = "day",
        metrics: list[str] | None = None,
    ) -> dict[str, Any]:
        target_ig_user_id = self._require_ig_user_id(ig_user_id)
        days = _clamp(days, 1, 90)
        period = period if period in {"day", "week", "days_28", "lifetime"} else "day"

        default_metrics = [
            "reach",
            "impressions",
            "profile_views",
            "website_clicks",
            "follower_count",
        ]
        metric_list = _unique_non_empty(metrics or default_metrics)

        since_dt = datetime.now(timezone.utc) - timedelta(days=days)
        until_dt = datetime.now(timezone.utc)

        insight_data: dict[str, Any] = {}
        metric_errors: dict[str, str] = {}

        for metric in metric_list:
            params: dict[str, Any] = {"metric": metric, "period": period}
            if period != "lifetime":
                params["since"] = int(since_dt.timestamp())
                params["until"] = int(until_dt.timestamp())

            try:
                payload = self.context.ig_client.get(f"{target_ig_user_id}/insights", params=params)
                data_items = payload.get("data", [])
                insight_data[metric] = data_items[0].get("values", []) if data_items else []
            except GraphAPIError as exc:
                metric_errors[metric] = str(exc)

        return {
            "ig_user_id": target_ig_user_id,
            "period": period,
            "since": since_dt.date().isoformat(),
            "until": until_dt.date().isoformat(),
            "insights": insight_data,
            "metric_errors": metric_errors,
        }

    def list_recent_media(
        self,
        ig_user_id: str | None = None,
        days: int = 30,
        limit: int = 20,
        include_insights: bool = True,
    ) -> dict[str, Any]:
        target_ig_user_id = self._require_ig_user_id(ig_user_id)
        days = _clamp(days, 1, 365)
        limit = _clamp(limit, 1, 100)

        fields = (
            "id,caption,media_type,media_product_type,media_url,thumbnail_url,"
            "permalink,timestamp,like_count,comments_count"
        )
        max_items = min(500, max(limit * 5, 100))
        rows = self.context.ig_client.collect_paginated(
            f"{target_ig_user_id}/media",
            params={"fields": fields, "limit": min(limit, 50)},
            max_items=max_items,
        )

        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        filtered = []

        for row in rows:
            ts = _parse_iso_datetime(row.get("timestamp"))
            if ts and ts >= cutoff:
                filtered.append(row)

        filtered.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        filtered = filtered[:limit]

        if include_insights:
            for row in filtered:
                metrics = self._default_media_metrics(row.get("media_type"))
                detail = self.get_media_insights(media_id=row.get("id"), metrics=metrics)
                row["insights"] = detail.get("insights", {})
                row["insight_metric_errors"] = detail.get("metric_errors", {})

        return {
            "ig_user_id": target_ig_user_id,
            "days": days,
            "count": len(filtered),
            "media": filtered,
        }

    def analyze_hashtags(
        self,
        ig_user_id: str | None = None,
        days: int = 60,
        limit: int = 60,
        min_tag_length: int = 2,
        min_count: int = 2,
        max_examples_per_tag: int = 3,
    ) -> dict[str, Any]:
        target_ig_user_id = self._require_ig_user_id(ig_user_id)
        days = _clamp(days, 1, 365)
        limit = _clamp(limit, 5, 100)
        min_tag_length = _clamp(min_tag_length, 1, 50)
        min_count = _clamp(min_count, 1, 20)
        max_examples_per_tag = _clamp(max_examples_per_tag, 0, 5)

        media_bundle = self.list_recent_media(
            ig_user_id=target_ig_user_id,
            days=days,
            limit=limit,
            include_insights=True,
        )
        media = media_bundle.get("media", [])
        tag_stats: dict[str, dict[str, Any]] = {}
        posts_with_hashtags = 0

        for post in media:
            caption = post.get("caption") or ""
            tags = _extract_hashtags(caption, min_length=min_tag_length)
            if not tags:
                continue
            posts_with_hashtags += 1

            metrics = _post_metrics(post)
            for tag in tags:
                key = _canonical_hashtag(tag)
                entry = tag_stats.get(key)
                if not entry:
                    entry = {
                        "tag": f"#{tag}",
                        "count": 0,
                        "total_engagement_score": 0,
                        "total_likes": 0,
                        "total_comments": 0,
                        "total_saved": 0,
                        "total_shares": 0,
                        "total_reach": 0,
                        "reach_points": 0,
                        "total_impressions": 0,
                        "impressions_points": 0,
                        "examples": [],
                    }
                    tag_stats[key] = entry

                entry["count"] += 1
                entry["total_engagement_score"] += metrics["engagement_score"]
                entry["total_likes"] += metrics["likes"]
                entry["total_comments"] += metrics["comments"]
                entry["total_saved"] += metrics["saved"]
                entry["total_shares"] += metrics["shares"]
                if metrics["reach"] is not None:
                    entry["total_reach"] += metrics["reach"]
                    entry["reach_points"] += 1
                if metrics["impressions"] is not None:
                    entry["total_impressions"] += metrics["impressions"]
                    entry["impressions_points"] += 1

                if max_examples_per_tag > 0:
                    entry["examples"].append(
                        {
                            "media_id": post.get("id"),
                            "permalink": post.get("permalink"),
                            "timestamp": post.get("timestamp"),
                            "engagement_score": metrics["engagement_score"],
                            "reach": metrics["reach"],
                        }
                    )

        tag_entries: list[dict[str, Any]] = []
        for entry in tag_stats.values():
            count = entry["count"]
            avg_reach = (
                round(entry["total_reach"] / entry["reach_points"], 2)
                if entry["reach_points"] > 0
                else None
            )
            avg_impressions = (
                round(entry["total_impressions"] / entry["impressions_points"], 2)
                if entry["impressions_points"] > 0
                else None
            )
            item = {
                "tag": entry["tag"],
                "count": count,
                "avg_engagement_score": round(entry["total_engagement_score"] / count, 2)
                if count
                else None,
                "avg_likes": round(entry["total_likes"] / count, 2) if count else None,
                "avg_comments": round(entry["total_comments"] / count, 2) if count else None,
                "avg_saved": round(entry["total_saved"] / count, 2) if count else None,
                "avg_shares": round(entry["total_shares"] / count, 2) if count else None,
                "avg_reach": avg_reach,
                "avg_impressions": avg_impressions,
            }

            if max_examples_per_tag > 0:
                examples = entry.get("examples", [])
                examples.sort(key=lambda x: x.get("engagement_score", 0), reverse=True)
                item["examples"] = examples[:max_examples_per_tag]

            tag_entries.append(item)

        tag_entries.sort(key=lambda x: (-x.get("count", 0), x.get("tag", "")))
        top_by_usage = tag_entries[:20]

        top_by_engagement = sorted(
            tag_entries,
            key=lambda x: (
                -(x.get("avg_engagement_score") or 0),
                -x.get("count", 0),
                x.get("tag", ""),
            ),
        )[:20]

        perf_values = [
            t.get("avg_engagement_score")
            for t in tag_entries
            if t.get("count", 0) >= min_count and t.get("avg_engagement_score") is not None
        ]
        median_perf = _median(perf_values) if perf_values else None

        core_tags = _unique_ordered([t["tag"] for t in top_by_usage[:8]])
        performance_tags = _unique_ordered(
            [t["tag"] for t in top_by_engagement if t.get("count", 0) >= min_count][:8]
        )
        explore_tags = _unique_ordered(
            [t["tag"] for t in top_by_engagement if t.get("count", 0) < min_count][:6]
        )
        low_perf_tags: list[str] = []
        if median_perf is not None:
            low_perf_candidates = [
                t
                for t in tag_entries
                if t.get("count", 0) >= min_count
                and t.get("avg_engagement_score") is not None
                and t.get("avg_engagement_score") < median_perf
            ]
            low_perf_candidates.sort(
                key=lambda x: (x.get("avg_engagement_score") or 0, -x.get("count", 0))
            )
            low_perf_tags = _unique_ordered([t["tag"] for t in low_perf_candidates[:6]])

        return {
            "ig_user_id": target_ig_user_id,
            "window_days": days,
            "posts_analyzed": len(media),
            "posts_with_hashtags": posts_with_hashtags,
            "unique_hashtags": len(tag_entries),
            "all_hashtags": [t["tag"] for t in tag_entries],
            "hashtag_stats": tag_entries,
            "top_hashtags_by_usage": top_by_usage,
            "top_hashtags_by_engagement": top_by_engagement,
            "hashtag_recommendations": {
                "core_tags": core_tags,
                "performance_tags": performance_tags,
                "explore_tags": explore_tags,
                "review_or_pause_tags": low_perf_tags,
                "notes": [
                    "Based on recent caption hashtags and post insights.",
                    "External trends and competitor data are not included.",
                ],
            },
            "data_freshness_utc": datetime.now(timezone.utc).isoformat(),
        }

    def analyze_hashtag_trends(
        self,
        trend_csv_path: str,
        *,
        tag_column: str | None = None,
        score_column: str | None = None,
        ig_user_id: str | None = None,
        days: int = 60,
        limit: int = 60,
        min_tag_length: int = 2,
        min_count: int = 2,
        max_trend_tags: int = 50,
        final_tag_limit: int = 30,
    ) -> dict[str, Any]:
        if not trend_csv_path:
            raise ValueError("trend_csv_path is required")

        internal = self.analyze_hashtags(
            ig_user_id=ig_user_id,
            days=days,
            limit=limit,
            min_tag_length=min_tag_length,
            min_count=min_count,
            max_examples_per_tag=3,
        )
        trend_payload = _load_trend_hashtags_csv(
            trend_csv_path,
            tag_column=tag_column,
            score_column=score_column,
            max_items=_clamp(max_trend_tags, 1, 300),
            min_tag_length=min_tag_length,
        )
        trend_tags = trend_payload.get("tags", [])

        internal_stats = internal.get("hashtag_stats", [])
        internal_map = {
            _canonical_hashtag((item.get("tag") or "").lstrip("#")): item for item in internal_stats
        }

        trend_overlap: list[dict[str, Any]] = []
        trend_only: list[str] = []
        for tag in trend_tags:
            key = _canonical_hashtag(tag.lstrip("#"))
            matched = internal_map.get(key)
            if matched:
                trend_overlap.append(
                    {
                        "tag": tag,
                        "count": matched.get("count"),
                        "avg_engagement_score": matched.get("avg_engagement_score"),
                        "avg_reach": matched.get("avg_reach"),
                        "avg_impressions": matched.get("avg_impressions"),
                    }
                )
            else:
                trend_only.append(tag)

        recommendations = internal.get("hashtag_recommendations", {})
        core_tags = recommendations.get("core_tags", [])
        performance_tags = recommendations.get("performance_tags", [])
        explore_tags = recommendations.get("explore_tags", [])

        trend_overlap_tags = [item.get("tag") for item in trend_overlap if item.get("tag")]
        trend_boost_tags = trend_only[:10]

        final_tags = _unique_ordered(
            core_tags
            + performance_tags
            + trend_overlap_tags
            + trend_boost_tags
            + explore_tags
        )[: _clamp(final_tag_limit, 5, 30)]

        return {
            "ig_user_id": internal.get("ig_user_id"),
            "window_days": internal.get("window_days"),
            "internal_hashtag_summary": {
                "posts_analyzed": internal.get("posts_analyzed"),
                "posts_with_hashtags": internal.get("posts_with_hashtags"),
                "unique_hashtags": internal.get("unique_hashtags"),
                "core_tags": core_tags,
                "performance_tags": performance_tags,
                "explore_tags": explore_tags,
            },
            "trend_source": trend_payload.get("source"),
            "trend_tags": trend_tags,
            "trend_overlap": trend_overlap,
            "trend_only": trend_only,
            "combined_recommendations": {
                "final_tags": final_tags,
                "trend_boost_tags": trend_boost_tags,
                "notes": [
                    "Trend CSV is manually collected input.",
                    "These are not Instagram official API trends.",
                ],
            },
            "warnings": trend_payload.get("warnings", []),
            "data_freshness_utc": datetime.now(timezone.utc).isoformat(),
        }

    def get_media_insights(
        self,
        media_id: str,
        metrics: list[str] | None = None,
    ) -> dict[str, Any]:
        if not media_id:
            raise ValueError("media_id is required")

        metric_list = _unique_non_empty(
            metrics
            or [
                "reach",
                "impressions",
                "saved",
                "shares",
                "total_interactions",
                "plays",
                "video_views",
            ]
        )

        insight_values: dict[str, Any] = {}
        metric_errors: dict[str, str] = {}

        for metric in metric_list:
            try:
                payload = self.context.ig_client.get(f"{media_id}/insights", params={"metric": metric})
                data_items = payload.get("data", [])
                if not data_items:
                    insight_values[metric] = None
                    continue
                insight_values[metric] = _latest_insight_value(data_items[0])
            except GraphAPIError as exc:
                metric_errors[metric] = str(exc)

        return {
            "media_id": media_id,
            "insights": insight_values,
            "metric_errors": metric_errors,
        }

    def run_comprehensive_analysis(
        self,
        ig_user_id: str | None = None,
        days: int = 30,
        media_limit: int = 20,
        include_raw_media: bool = False,
    ) -> dict[str, Any]:
        target_ig_user_id = self._require_ig_user_id(ig_user_id)
        days = _clamp(days, 1, 90)
        media_limit = _clamp(media_limit, 5, 100)

        profile = self.get_account_overview(ig_user_id=target_ig_user_id)
        account_insights = self.get_account_insights(
            ig_user_id=target_ig_user_id,
            days=days,
            period="day",
        )
        media_bundle = self.list_recent_media(
            ig_user_id=target_ig_user_id,
            days=days,
            limit=media_limit,
            include_insights=True,
        )

        media = media_bundle.get("media", [])
        summary = self._summarize_media(profile=profile, media=media, days=days)
        account_summary = self._summarize_account_insights(account_insights)

        output: dict[str, Any] = {
            "ig_user_id": target_ig_user_id,
            "window_days": days,
            "profile": profile,
            "account_insights": account_insights,
            "account_insight_summary": account_summary,
            "content_summary": summary,
            "data_freshness_utc": datetime.now(timezone.utc).isoformat(),
        }

        if include_raw_media:
            output["raw_media"] = media

        return output

    @staticmethod
    def _pick_best_candidate(
        candidates: list[dict[str, Any]],
        identifier: str | None,
    ) -> dict[str, Any] | None:
        if not candidates:
            return None
        if not identifier:
            return candidates[0]

        key = identifier.lower().strip()
        for candidate in candidates:
            if key == (candidate.get("ig_username") or "").lower():
                return candidate
        for candidate in candidates:
            if key == (candidate.get("page_name") or "").lower():
                return candidate
        return candidates[0]

    def _require_ig_user_id(self, ig_user_id: str | None) -> str:
        target = self._normalize_ig_user_id(
            ig_user_id=ig_user_id or self.context.default_ig_user_id,
            page_id=self.context.default_page_id,
        )
        if target:
            return target

        if self.context.default_page_id:
            page_mapping = self.get_page_instagram_account(page_id=self.context.default_page_id)
            resolved = page_mapping.get("ig_user_id")
            if resolved:
                return resolved

        raise ValueError(
            "ig_user_id is required. Set --default-ig-user-id or --default-page-id."
        )

    def _normalize_ig_user_id(
        self,
        ig_user_id: str | None,
        page_id: str | None,
    ) -> str | None:
        if not ig_user_id:
            return None

        candidate = ig_user_id.strip()
        if not candidate:
            return None

        target_page_id = page_id or self.context.default_page_id
        if target_page_id and candidate == target_page_id:
            mapping = self.get_page_instagram_account(page_id=target_page_id)
            return mapping.get("ig_user_id")

        # Common case: page ID was accidentally passed as IG user ID.
        if not candidate.startswith("1784"):
            try:
                mapping = self.get_page_instagram_account(page_id=candidate)
                resolved = mapping.get("ig_user_id")
                if resolved:
                    return resolved
            except Exception:  # noqa: BLE001
                return candidate

        return candidate

    @staticmethod
    def _default_media_metrics(media_type: str | None) -> list[str]:
        base = ["reach", "impressions", "saved", "shares", "total_interactions"]
        media_type = (media_type or "").upper()
        if media_type in {"VIDEO", "REEL"}:
            return base + ["plays", "video_views"]
        return base

    @staticmethod
    def _summarize_media(
        profile: dict[str, Any],
        media: list[dict[str, Any]],
        days: int,
    ) -> dict[str, Any]:
        by_type: dict[str, int] = {}
        scored_posts: list[dict[str, Any]] = []
        total_likes = 0
        total_comments = 0
        total_interactions = 0
        timestamps: list[datetime] = []

        for post in media:
            media_type = post.get("media_type") or "UNKNOWN"
            by_type[media_type] = by_type.get(media_type, 0) + 1

            likes = _to_int(post.get("like_count"))
            comments = _to_int(post.get("comments_count"))
            insights = post.get("insights") or {}
            saved = _to_int(insights.get("saved"))
            shares = _to_int(insights.get("shares"))
            interactions = _to_int(insights.get("total_interactions"))
            engagement_score = max(interactions, likes + comments + saved + shares)

            total_likes += likes
            total_comments += comments
            total_interactions += engagement_score

            ts = _parse_iso_datetime(post.get("timestamp"))
            if ts:
                timestamps.append(ts)

            scored_posts.append(
                {
                    "media_id": post.get("id"),
                    "media_type": media_type,
                    "timestamp": post.get("timestamp"),
                    "permalink": post.get("permalink"),
                    "like_count": likes,
                    "comments_count": comments,
                    "saved": saved,
                    "shares": shares,
                    "engagement_score": engagement_score,
                }
            )

        scored_posts.sort(key=lambda x: x.get("engagement_score", 0), reverse=True)
        total_posts = len(media)

        followers = _to_int(profile.get("followers_count"))
        avg_engagement = (total_interactions / total_posts) if total_posts else 0.0
        engagement_rate = (avg_engagement / followers * 100.0) if followers > 0 else None

        posts_per_week = None
        if timestamps:
            oldest = min(timestamps)
            newest = max(timestamps)
            span_days = max((newest - oldest).days + 1, 1)
            posts_per_week = round(total_posts / span_days * 7, 2)
        elif total_posts:
            posts_per_week = round(total_posts / max(days, 1) * 7, 2)

        return {
            "window_days": days,
            "posts_analyzed": total_posts,
            "posts_per_type": by_type,
            "avg_likes": round(total_likes / total_posts, 2) if total_posts else 0,
            "avg_comments": round(total_comments / total_posts, 2) if total_posts else 0,
            "avg_engagement_score": round(avg_engagement, 2),
            "engagement_rate_by_followers_percent": round(engagement_rate, 3)
            if engagement_rate is not None
            else None,
            "posts_per_week": posts_per_week,
            "top_posts": scored_posts[:5],
        }

    @staticmethod
    def _summarize_account_insights(account_insights: dict[str, Any]) -> dict[str, Any]:
        insight_data = account_insights.get("insights", {})
        summary: dict[str, Any] = {}

        for metric, values in insight_data.items():
            numeric_values = []
            for point in values:
                value = point.get("value") if isinstance(point, dict) else None
                if isinstance(value, (int, float)):
                    numeric_values.append(float(value))

            if not numeric_values:
                summary[metric] = {
                    "points": len(values),
                    "sum": None,
                    "avg": None,
                    "latest": None,
                }
                continue

            summary[metric] = {
                "points": len(numeric_values),
                "sum": round(sum(numeric_values), 2),
                "avg": round(sum(numeric_values) / len(numeric_values), 2),
                "latest": round(numeric_values[-1], 2),
            }

        return summary


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "list_managed_pages",
        "description": "List managed Facebook Pages and linked Instagram accounts.",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Maximum number of pages to return.",
                }
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "resolve_instagram_account",
        "description": "Resolve the Instagram Business account from identifiers or page mapping.",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "identifier": {"type": "string", "description": "Page name or IG username."},
                "page_id": {"type": "string", "description": "Facebook Page ID"},
                "ig_user_id": {"type": "string", "description": "Instagram Business User ID"},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_page_instagram_account",
        "description": "Get linked Instagram account by Facebook Page ID.",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "page_id": {"type": "string", "description": "Facebook Page ID"}
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_account_overview",
        "description": "Fetch Instagram account profile overview.",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "ig_user_id": {"type": "string", "description": "Instagram Business User ID"}
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_account_insights",
        "description": "Fetch Instagram account insights for the given period.",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "ig_user_id": {"type": "string"},
                "days": {"type": "integer", "minimum": 1, "maximum": 90},
                "period": {
                    "type": "string",
                    "enum": ["day", "week", "days_28", "lifetime"],
                    "description": "Insight period.",
                },
                "metrics": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Metrics to query.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "list_recent_media",
        "description": "List recent media for an Instagram account.",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "ig_user_id": {"type": "string"},
                "days": {"type": "integer", "minimum": 1, "maximum": 365},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                "include_insights": {"type": "boolean"},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "analyze_hashtags",
        "description": "Analyze hashtags in recent captions and summarize performance.",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "ig_user_id": {"type": "string"},
                "days": {"type": "integer", "minimum": 1, "maximum": 365},
                "limit": {"type": "integer", "minimum": 5, "maximum": 100},
                "min_tag_length": {"type": "integer", "minimum": 1, "maximum": 50},
                "min_count": {"type": "integer", "minimum": 1, "maximum": 20},
                "max_examples_per_tag": {"type": "integer", "minimum": 0, "maximum": 5},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "analyze_hashtag_trends",
        "description": "Combine trend CSV hashtags with internal performance to recommend sets.",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "trend_csv_path": {"type": "string"},
                "tag_column": {"type": "string"},
                "score_column": {"type": "string"},
                "ig_user_id": {"type": "string"},
                "days": {"type": "integer", "minimum": 1, "maximum": 365},
                "limit": {"type": "integer", "minimum": 5, "maximum": 100},
                "min_tag_length": {"type": "integer", "minimum": 1, "maximum": 50},
                "min_count": {"type": "integer", "minimum": 1, "maximum": 20},
                "max_trend_tags": {"type": "integer", "minimum": 1, "maximum": 300},
                "final_tag_limit": {"type": "integer", "minimum": 5, "maximum": 30},
            },
            "required": ["trend_csv_path"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_media_insights",
        "description": "Fetch insights for a single media item.",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "media_id": {"type": "string"},
                "metrics": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["media_id"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "run_comprehensive_analysis",
        "description": "Run a full account analysis (profile, insights, media summary).",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "ig_user_id": {"type": "string"},
                "days": {"type": "integer", "minimum": 1, "maximum": 90},
                "media_limit": {"type": "integer", "minimum": 5, "maximum": 100},
                "include_raw_media": {"type": "boolean"},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
]


def run_agent_query(
    openai_client: OpenAI,
    tool_registry: dict[str, Callable[..., Any]],
    query: str,
    *,
    model: str,
    max_tool_rounds: int,
    verbose: bool,
) -> tuple[str, Any]:
    response = openai_client.responses.create(
        model=model,
        instructions=DEVELOPER_INSTRUCTIONS,
        input=query,
        tools=TOOL_SCHEMAS,
        parallel_tool_calls=False,
    )

    for _ in range(max_tool_rounds):
        function_calls = [item for item in response.output if getattr(item, "type", None) == "function_call"]
        if not function_calls:
            break

        tool_outputs = _run_tool_calls(
            function_calls=function_calls,
            tool_registry=tool_registry,
            on_status=(lambda text: print(text, file=sys.stderr)) if verbose else None,
        )

        response = openai_client.responses.create(
            model=model,
            previous_response_id=response.id,
            instructions=DEVELOPER_INSTRUCTIONS,
            input=tool_outputs,
            tools=TOOL_SCHEMAS,
            parallel_tool_calls=False,
        )

    return _extract_output_text(response), response


def run_agent_query_stream(
    openai_client: OpenAI,
    tool_registry: dict[str, Callable[..., Any]],
    query: str,
    *,
    model: str,
    max_tool_rounds: int,
    on_text_delta: Callable[[str], None] | None = None,
    on_status: Callable[[str], None] | None = None,
) -> tuple[str, Any]:
    response = _stream_response_round(
        openai_client=openai_client,
        model=model,
        input_payload=query,
        previous_response_id=None,
        on_text_delta=on_text_delta,
        on_status=on_status,
    )

    for _ in range(max_tool_rounds):
        function_calls = [item for item in response.output if getattr(item, "type", None) == "function_call"]
        if not function_calls:
            break

        tool_outputs = _run_tool_calls(
            function_calls=function_calls,
            tool_registry=tool_registry,
            on_status=on_status,
        )

        response = _stream_response_round(
            openai_client=openai_client,
            model=model,
            input_payload=tool_outputs,
            previous_response_id=response.id,
            on_text_delta=on_text_delta,
            on_status=on_status,
        )

    return _extract_output_text(response), response


def _run_tool_calls(
    function_calls: list[Any],
    tool_registry: dict[str, Callable[..., Any]],
    on_status: Callable[[str], None] | None,
) -> list[dict[str, str]]:
    tool_outputs: list[dict[str, str]] = []

    for call in function_calls:
        args = _safe_json_loads(getattr(call, "arguments", "{}"))
        tool_name = getattr(call, "name", "")
        if on_status:
            on_status(f"[tool-call] {tool_name} args={json.dumps(args, ensure_ascii=False)}")

        result = _execute_tool(tool_registry, tool_name, args)
        if on_status:
            on_status(f"[tool-result] {tool_name} ok={result.get('ok')}")

        tool_outputs.append(
            {
                "type": "function_call_output",
                "call_id": getattr(call, "call_id"),
                "output": json.dumps(result, ensure_ascii=False),
            }
        )

    return tool_outputs


def _stream_response_round(
    *,
    openai_client: OpenAI,
    model: str,
    input_payload: Any,
    previous_response_id: str | None,
    on_text_delta: Callable[[str], None] | None,
    on_status: Callable[[str], None] | None,
) -> Any:
    completed_response = None
    create_params: dict[str, Any] = {
        "model": model,
        "instructions": DEVELOPER_INSTRUCTIONS,
        "input": input_payload,
        "tools": TOOL_SCHEMAS,
        "parallel_tool_calls": False,
        "stream": True,
    }
    if previous_response_id:
        create_params["previous_response_id"] = previous_response_id

    with openai_client.responses.create(**create_params) as stream:
        for event in stream:
            event_type = getattr(event, "type", "")
            if event_type == "response.output_text.delta":
                delta = getattr(event, "delta", "")
                if delta and on_text_delta:
                    on_text_delta(delta)
                continue

            if event_type == "error":
                message = getattr(event, "message", "Streaming error")
                raise RuntimeError(str(message))

            if event_type in {"response.failed", "response.incomplete"}:
                failed_response = getattr(event, "response", None)
                err = getattr(failed_response, "error", None)
                if on_status:
                    on_status(f"[stream-{event_type}] {err}")
                continue

            if event_type == "response.completed":
                completed_response = getattr(event, "response", None)

    if completed_response is None:
        raise RuntimeError("Streaming ended without response.completed event.")

    return completed_response


def build_tool_registry(toolbox: InstagramTools) -> dict[str, Callable[..., Any]]:
    return {
        "list_managed_pages": toolbox.list_managed_pages,
        "resolve_instagram_account": toolbox.resolve_instagram_account,
        "get_page_instagram_account": toolbox.get_page_instagram_account,
        "get_account_overview": toolbox.get_account_overview,
        "get_account_insights": toolbox.get_account_insights,
        "list_recent_media": toolbox.list_recent_media,
        "analyze_hashtags": toolbox.analyze_hashtags,
        "analyze_hashtag_trends": toolbox.analyze_hashtag_trends,
        "get_media_insights": toolbox.get_media_insights,
        "run_comprehensive_analysis": toolbox.run_comprehensive_analysis,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Instagram Graph API + OpenAI Function Calling CLI",
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Natural-language query for the analyzer.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
        help=f"OpenAI model ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--api-version",
        default=os.getenv("IG_GRAPH_API_VERSION", DEFAULT_GRAPH_API_VERSION),
        help=f"Instagram Graph API version (default: {DEFAULT_GRAPH_API_VERSION})",
    )
    parser.add_argument(
        "--default-page-id",
        default=os.getenv("IG_PAGE_ID"),
        help="Default Facebook Page ID.",
    )
    parser.add_argument(
        "--default-ig-user-id",
        default=os.getenv("IG_USER_ID"),
        help="Default Instagram Business User ID.",
    )
    parser.add_argument(
        "--trend-csv",
        default=os.getenv("IG_TREND_CSV"),
        help="手動で取得したトレンドハッシュタグCSVのパス"
    )
    parser.add_argument(
        "--trend-tag-column",
        default=os.getenv("IG_TREND_TAG_COLUMN"),
        help="CSVのハッシュタグ列名(任意)"
    )
    parser.add_argument(
        "--trend-score-column",
        default=os.getenv("IG_TREND_SCORE_COLUMN"),
        help="CSVのスコア列名(任意)"
    )
    parser.add_argument(
        "--max-tool-rounds",
        type=int,
        default=8,
        help="Maximum tool-calling rounds.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show verbose tool logs.",
    )
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable streaming output.",
    )
    parser.add_argument(
        "--dump-json",
        action="store_true",
        help="Dump raw response JSON.",
    )
    return parser.parse_args()


def resolve_query(args: argparse.Namespace) -> str:
    if args.query:
        return " ".join(args.query).strip()

    if not sys.stdin.isatty():
        piped = sys.stdin.read().strip()
        if piped:
            return piped

    return input("Enter your query: ").strip()


def compose_query_context(query: str, args: argparse.Namespace) -> str:
    context_lines = [query]

    runtime_context = []
    if args.default_page_id:
        runtime_context.append(f"default_page_id={args.default_page_id}")
    if args.default_ig_user_id:
        runtime_context.append(f"default_ig_user_id={args.default_ig_user_id}")
    if args.trend_csv:
        runtime_context.append(f"trend_csv_path={args.trend_csv}")
    if args.trend_tag_column:
        runtime_context.append(f"trend_tag_column={args.trend_tag_column}")
    if args.trend_score_column:
        runtime_context.append(f"trend_score_column={args.trend_score_column}")

    if runtime_context:
        context_lines.append("\n[runtime_context]")
        context_lines.extend(runtime_context)

    return "\n".join(context_lines).strip()


def main() -> int:
    load_dotenv()
    args = parse_args()

    query = resolve_query(args)
    if not query:
        print("Query is required. Provide a prompt to run analysis.", file=sys.stderr)
        return 1

    openai_api_key = os.getenv("OPENAI_API_KEY")
    meta_access_token = os.getenv("META_ACCESS_TOKEN")

    if not openai_api_key:
        print("OPENAI_API_KEY is not set.", file=sys.stderr)
        return 1
    if not meta_access_token:
        print("META_ACCESS_TOKEN is not set.", file=sys.stderr)
        return 1

    openai_client = OpenAI(api_key=openai_api_key)
    ig_client = InstagramGraphClient(
        access_token=meta_access_token,
        api_version=args.api_version,
    )

    toolbox = InstagramTools(
        ToolContext(
            ig_client=ig_client,
            default_page_id=args.default_page_id,
            default_ig_user_id=args.default_ig_user_id,
            verbose=args.verbose,
        )
    )
    tool_registry = build_tool_registry(toolbox)

    final_query = compose_query_context(query, args)

    streamed_chunks: list[str] = []

    try:
        if args.stream:
            def on_text_delta(delta: str) -> None:
                streamed_chunks.append(delta)
                print(delta, end="", flush=True)

            def on_status(text: str) -> None:
                if args.verbose:
                    print(text, file=sys.stderr)

            answer_text, raw_response = run_agent_query_stream(
                openai_client=openai_client,
                tool_registry=tool_registry,
                query=final_query,
                model=args.model,
                max_tool_rounds=max(1, args.max_tool_rounds),
                on_text_delta=on_text_delta,
                on_status=on_status,
            )
        else:
            answer_text, raw_response = run_agent_query(
                openai_client=openai_client,
                tool_registry=tool_registry,
                query=final_query,
                model=args.model,
                max_tool_rounds=max(1, args.max_tool_rounds),
                verbose=args.verbose,
            )
    except Exception as exc:  # noqa: BLE001
        print(f"Runtime error: {exc}", file=sys.stderr)
        return 1

    if args.stream:
        streamed = "".join(streamed_chunks)
        if answer_text.startswith(streamed):
            tail = answer_text[len(streamed):]
            if tail:
                print(tail, end="", flush=True)
        elif not streamed:
            print(answer_text, end="", flush=True)
        print()
    else:
        print(answer_text)

    if args.dump_json:
        dumped = raw_response.model_dump()
        print("\n--- raw_response ---")
        print(json.dumps(dumped, ensure_ascii=False, indent=2))

    return 0


def _execute_tool(
    tool_registry: dict[str, Callable[..., Any]],
    tool_name: str,
    args: dict[str, Any],
) -> dict[str, Any]:
    func = tool_registry.get(tool_name)
    if not func:
        return {"ok": False, "error": f"Unknown tool: {tool_name}"}

    try:
        result = func(**args)
        return {"ok": True, "result": result}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


def _extract_output_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return output_text

    chunks: list[str] = []
    for item in getattr(response, "output", []):
        if getattr(item, "type", None) != "message":
            continue
        for content in getattr(item, "content", []):
            text = getattr(content, "text", None)
            if text:
                chunks.append(text)

    if chunks:
        return "\n".join(chunks)

    return "No output text was returned. Use --dump-json to inspect the raw response."


def _safe_json_loads(raw: str) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _is_unknown_field_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "nonexisting field" in message or "unknown field" in message


def _latest_insight_value(entry: dict[str, Any]) -> Any:
    values = entry.get("values") or []
    if not values:
        return None
    latest = values[-1]
    if isinstance(latest, dict):
        return latest.get("value")
    return latest


def _parse_iso_datetime(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def _to_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clamp(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(value, maximum))


def _load_trend_hashtags_csv(
    path: str,
    *,
    tag_column: str | None,
    score_column: str | None,
    max_items: int,
    min_tag_length: int,
) -> dict[str, Any]:
    warnings: list[str] = []
    if not path:
        raise ValueError("trend_csv_path is required")

    csv_path = Path(path)
    if not csv_path.is_absolute():
        csv_path = Path.cwd() / csv_path
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    tags: list[str] = []
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(2048)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel

        reader = csv.reader(handle, dialect)
        first_row = next(reader, None)
        if not first_row:
            return {
                "source": str(csv_path),
                "tags": [],
                "rows": [],
                "warnings": ["CSV is empty"],
            }

        header = [cell.strip() for cell in first_row]
        header_lower = [cell.lower() for cell in header]

        tag_index = None
        score_index = None
        has_header = False

        if tag_column and tag_column.lower() in header_lower:
            tag_index = header_lower.index(tag_column.lower())
            has_header = True
        elif tag_column:
            warnings.append(f"tag_column not found: {tag_column}")
        else:
            for candidate in ("hashtag", "tag", "tags", "name"):
                if candidate in header_lower:
                    tag_index = header_lower.index(candidate)
                    has_header = True
                    break

        if score_column and score_column.lower() in header_lower:
            score_index = header_lower.index(score_column.lower())
            has_header = True
        elif score_column:
            warnings.append(f"score_column not found: {score_column}")
        else:
            for candidate in ("score", "rank", "weight"):
                if candidate in header_lower:
                    score_index = header_lower.index(candidate)
                    if tag_index is None:
                        tag_index = 0
                        has_header = False
                    break

        if tag_index is None:
            tag_index = 0
            data_iter = chain([first_row], reader)
        else:
            data_iter = reader if has_header else chain([first_row], reader)

        for row in data_iter:
            if tag_index >= len(row):
                continue
            raw_tag = row[tag_index]
            if raw_tag is None:
                continue
            cleaned = _normalize_hashtag_text(str(raw_tag).lstrip("#＃"), min_length=min_tag_length)
            if not cleaned:
                continue
            key = _canonical_hashtag(cleaned)
            if key in seen:
                continue
            seen.add(key)

            tag = f"#{cleaned}"
            score = None
            if score_index is not None and score_index < len(row):
                score = _to_float(row[score_index])

            tags.append(tag)
            rows.append({"tag": tag, "score": score})
            if len(tags) >= max_items:
                break

    if not tags:
        warnings.append("No valid hashtags found in CSV")

    return {
        "source": str(csv_path),
        "tags": tags,
        "rows": rows,
        "warnings": warnings,
    }


def _unique_non_empty(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if not value:
            continue
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


_HASHTAG_PATTERN = re.compile(r"[#＃]([^\s#＃]+)")


def _canonical_hashtag(tag: str) -> str:
    return tag.casefold()


def _extract_hashtags(caption: str, *, min_length: int) -> list[str]:
    if not caption:
        return []
    tags: list[str] = []
    normalized = caption.replace("＃", "#")
    for match in _HASHTAG_PATTERN.finditer(normalized):
        raw = match.group(1)
        cleaned = _normalize_hashtag_text(raw, min_length=min_length)
        if cleaned:
            tags.append(cleaned)
    return tags


def _normalize_hashtag_text(raw: str, *, min_length: int) -> str | None:
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None

    cleaned_chars: list[str] = []
    for ch in text:
        if ch == "_" or ch.isalnum():
            cleaned_chars.append(ch)
        else:
            break

    if not cleaned_chars:
        return None

    cleaned = "".join(cleaned_chars)
    if len(cleaned) < min_length:
        return None
    return cleaned


def _insight_value(
    insights: dict[str, Any],
    metric_errors: dict[str, Any],
    key: str,
) -> int | None:
    if metric_errors and key in metric_errors:
        return None
    value = insights.get(key)
    if value is None:
        return None
    return _to_int(value)


def _post_metrics(post: dict[str, Any]) -> dict[str, Any]:
    likes = _to_int(post.get("like_count"))
    comments = _to_int(post.get("comments_count"))
    insights = post.get("insights") or {}
    metric_errors = post.get("insight_metric_errors") or {}
    saved = _to_int(insights.get("saved"))
    shares = _to_int(insights.get("shares"))
    interactions = _to_int(insights.get("total_interactions"))
    engagement_score = max(interactions, likes + comments + saved + shares)
    reach = _insight_value(insights, metric_errors, "reach")
    impressions = _insight_value(insights, metric_errors, "impressions")

    return {
        "likes": likes,
        "comments": comments,
        "saved": saved,
        "shares": shares,
        "engagement_score": engagement_score,
        "reach": reach,
        "impressions": impressions,
    }


def _unique_ordered(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _median(values: list[float | int]) -> float | None:
    if not values:
        return None
    sorted_values = sorted(float(v) for v in values)
    mid = len(sorted_values) // 2
    if len(sorted_values) % 2 == 1:
        return sorted_values[mid]
    return (sorted_values[mid - 1] + sorted_values[mid]) / 2


if __name__ == "__main__":
    raise SystemExit(main())
