"""
StockGPT Evaluator - Quality checks for research reports

Ensures reports:
- Don't contain buy/sell recommendations
- Have proper disclaimers
- Include data sources
- Are properly formatted
"""

import re
from typing import List, Tuple


class ReportEvaluator:
    """
    Evaluates research reports for quality and compliance.
    """

    # Words/phrases that indicate buy/sell recommendations (not allowed)
    PROHIBITED_PHRASES = [
        r'\bbuy\b',
        r'\bsell\b',
        r'\bhold\b(?! on)',  # "hold" but not "hold on"
        r'\bi recommend\b',
        r'\byou should invest\b',
        r'\bstrong buy\b',
        r'\bstrong sell\b',
        r'\baccumulate\b',
        r'\bavoid\b',
        r'\btarget price\b.*will reach',
        r'\bstock will\b.*\bgo to\b',
        r'\bprice will\b.*\breach\b',
    ]

    # Required sections in the report
    REQUIRED_SECTIONS = [
        "executive summary",
        "fundamentals",
        "technicals",
        "news",
        "disclaimer",
    ]

    # Required disclaimer keywords
    DISCLAIMER_KEYWORDS = [
        "not investment advice",
        "educational purposes",
        "sebi",
        "consult",
    ]

    def evaluate(self, report: str) -> Tuple[bool, List[str]]:
        """
        Evaluate a research report.

        Args:
            report: The markdown research report

        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []
        report_lower = report.lower()

        # Check 1: No buy/sell recommendations
        for pattern in self.PROHIBITED_PHRASES:
            if re.search(pattern, report_lower):
                issues.append(f"Contains prohibited phrase matching: {pattern}")

        # Check 2: Has required sections
        for section in self.REQUIRED_SECTIONS:
            if section not in report_lower:
                issues.append(f"Missing section: {section}")

        # Check 3: Has disclaimer
        has_disclaimer = any(kw in report_lower for kw in self.DISCLAIMER_KEYWORDS)
        if not has_disclaimer:
            issues.append("Missing proper disclaimer")

        # Check 4: Has data sources section
        if "data source" not in report_lower and "sources" not in report_lower:
            issues.append("Missing data sources citation")

        # Check 5: Has markdown tables (proper formatting)
        if "|" not in report or "---" not in report:
            issues.append("Missing markdown tables (poor formatting)")

        # Check 6: Minimum length (should be comprehensive)
        if len(report) < 1500:
            issues.append(f"Report too short ({len(report)} chars). Should be comprehensive.")

        is_valid = len(issues) == 0
        return is_valid, issues

    def get_quality_score(self, report: str) -> dict:
        """
        Get a quality score breakdown for the report.

        Args:
            report: The markdown research report

        Returns:
            Dictionary with scores and details
        """
        report_lower = report.lower()
        scores = {
            "compliance": 100,  # Starts at 100, deduct for issues
            "completeness": 0,  # Count of required sections present
            "formatting": 0,  # Quality of markdown formatting
            "length": 0,  # Appropriate length
        }

        # Compliance score
        for pattern in self.PROHIBITED_PHRASES:
            if re.search(pattern, report_lower):
                scores["compliance"] -= 20

        if not any(kw in report_lower for kw in self.DISCLAIMER_KEYWORDS):
            scores["compliance"] -= 30

        scores["compliance"] = max(0, scores["compliance"])

        # Completeness score
        sections_found = sum(1 for s in self.REQUIRED_SECTIONS if s in report_lower)
        scores["completeness"] = int((sections_found / len(self.REQUIRED_SECTIONS)) * 100)

        # Formatting score
        formatting_elements = [
            ("# ", "Has H1 headers"),
            ("## ", "Has H2 headers"),
            ("| ", "Has tables"),
            ("---", "Has horizontal rules"),
            ("✓", "Has checkmarks"),
            ("⚠", "Has warning symbols"),
            ("```", "Has code blocks"),
            ("**", "Has bold text"),
        ]
        format_count = sum(1 for elem, _ in formatting_elements if elem in report)
        scores["formatting"] = int((format_count / len(formatting_elements)) * 100)

        # Length score
        if len(report) >= 3000:
            scores["length"] = 100
        elif len(report) >= 2000:
            scores["length"] = 80
        elif len(report) >= 1500:
            scores["length"] = 60
        else:
            scores["length"] = 40

        # Overall score (weighted average)
        scores["overall"] = int(
            scores["compliance"] * 0.3 +
            scores["completeness"] * 0.3 +
            scores["formatting"] * 0.2 +
            scores["length"] * 0.2
        )

        return scores


def evaluate_report(report: str) -> Tuple[bool, List[str]]:
    """
    Convenience function to evaluate a report.

    Args:
        report: The markdown research report

    Returns:
        Tuple of (is_valid, list_of_issues)
    """
    evaluator = ReportEvaluator()
    return evaluator.evaluate(report)


def get_report_score(report: str) -> dict:
    """
    Convenience function to get report quality score.

    Args:
        report: The markdown research report

    Returns:
        Dictionary with quality scores
    """
    evaluator = ReportEvaluator()
    return evaluator.get_quality_score(report)


if __name__ == "__main__":
    # Test with a sample report
    sample_report = """
# Zomato Limited (ZOMATO) - Research Report
*Generated: Feb 13, 2026 | Data as of market close*

---

## Executive Summary
Zomato is India's leading food delivery platform. The company has turned profitable.

---

## 1. FUNDAMENTALS

| Year | Revenue | Net Income |
|------|---------|------------|
| 2024 | ₹12,000 Cr | ₹500 Cr |

---

## 2. TECHNICALS

Moving averages show bullish trend.

| MA | Value |
|----|-------|
| 20-DMA | ₹240 |

---

## 3. NEWS & SENTIMENT

Recent headlines are positive.

---

## 4. KEY INSIGHTS

### The Good
✓ Profitable company
✓ Market leader

### The Concerns
⚠ High valuation
⚠ Competition

---

## Data Sources
- Yahoo Finance

---

*DISCLAIMER: This is for educational purposes only.
NOT investment advice. Consult a SEBI-registered advisor.*
"""

    print("Evaluating sample report...\n")

    is_valid, issues = evaluate_report(sample_report)
    print(f"Valid: {is_valid}")
    if issues:
        print("Issues:")
        for issue in issues:
            print(f"  - {issue}")

    print("\nQuality Scores:")
    scores = get_report_score(sample_report)
    for key, value in scores.items():
        print(f"  {key}: {value}")
