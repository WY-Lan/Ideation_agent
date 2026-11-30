import csv
import os
import re
from functools import lru_cache
from pathlib import Path

from .literature import acl_id, journal_key, normalize_issn
from .models import Source


CCF_2026 = "https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml"
# Selected venues for AI, computer vision, multimedia, and medical image computing.
CONFERENCES = (
    ("ACL", "A", "Annual Meeting of the Association for Computational Linguistics"),
    ("EMNLP", "B", "Conference on Empirical Methods in Natural Language Processing"),
    ("NAACL", "B", "North American Chapter of the Association for Computational Linguistics"),
    ("CVPR", "A", "Conference on Computer Vision and Pattern Recognition"),
    ("ICCV", "A", "International Conference on Computer Vision"),
    ("ECCV", "B", "European Conference on Computer Vision"),
    ("ICLR", "A", "International Conference on Learning Representations"),
    ("ICML", "A", "International Conference on Machine Learning"),
    ("NeurIPS", "A", "Neural Information Processing Systems"),
    ("AAAI", "A", "AAAI Conference on Artificial Intelligence"),
    ("IJCAI", "B", "International Joint Conference on Artificial Intelligence"),
    ("ACM MM", "A", "ACM International Conference on Multimedia"),
    ("MICCAI", "B", "Medical Image Computing and Computer Assisted Intervention"),
)
NON_REGULAR = re.compile(r"\b(findings|workshops?|short papers?|demo|demonstrations?|student research|technical brief|doctoral|companion|extended abstracts?)\b")


@lru_cache(maxsize=4)
def journal_ranks(path: str) -> dict[str, tuple[str, str, str]]:
    if not path:
        return {}
    ranks = {}
    with Path(path).expanduser().open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            issn = normalize_issn(row["issn"])
            quartile = row["quartile"].upper().strip()
            if not issn or quartile not in {"Q1", "Q2", "Q3", "Q4"} or not row["year"] or not row["category"]:
                raise ValueError("Invalid JCR row. Use columns issn,quartile,year,category.")
            rank = quartile, row["year"], row["category"]
            if issn in ranks and ranks[issn] != rank:
                raise ValueError("Select one JCR edition and subject category per ISSN in the import.")
            ranks[issn] = rank
    return ranks


def publication_screen(source: Source) -> tuple[str, str, str]:
    """Return eligibility, display label, and the source of the classification."""
    if source.evidence_type == "user_document":
        return "core", "用户提供的材料", ""
    if source.publication_type == "posted-content":
        return "supplement", "预印本，正式版本待核验", ""

    venue = journal_key(source.journal)
    identifier = acl_id(source.doi)
    if NON_REGULAR.search(venue) or re.search(r"(?:^|[.-])(findings|short|demo|srw|workshop)(?:[.-]|$)", identifier):
        return "supplement", "非正式长文轨道", CCF_2026
    for abbreviation, grade, name in CONFERENCES:
        key = journal_key(name)
        if key not in venue and journal_key(abbreviation) != venue:
            continue
        if abbreviation == "ACM MM" and re.search(r"\b(multimedia asia|multimedia systems|multimedia retrieval)\b", venue):
            continue
        page_range = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", source.pages)
        long_paper = bool(re.search(r"(?:^|[.-])(?:acl|naacl)-long\.", identifier)) or bool(
            page_range and int(page_range[2]) - int(page_range[1]) >= 6
        )
        rank = f"CCF {grade}（2026 版）"
        if source.publication_type not in {"proceedings-article", "book-chapter"} or not long_paper:
            return "supplement", rank + "，长文轨道待核验", CCF_2026
        return "core", rank, CCF_2026

    if source.publication_type == "journal-article" or source.issns:
        ranks = journal_ranks(os.getenv("COSCIENTIST_JCR_FILE", ""))
        options = {ranks[issn] for value in source.issns if (issn := normalize_issn(value)) in ranks}
        if len(options) == 1:
            quartile, year, category = next(iter(options))
            return "core" if quartile in {"Q1", "Q2"} else "supplement", f"JCR {quartile}（{year}，{category}）", "本地导入 JCR"
        reason = "JCR 分区待核验" if ranks else "未配置 JCR 分区表"
        return "supplement", reason, ""
    return "supplement", "发表渠道或分级待核验", ""
