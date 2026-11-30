import asyncio
import hashlib
import html
import re
import threading
import time
from itertools import zip_longest
from urllib.parse import quote, unquote, urlsplit
from xml.etree import ElementTree

import httpx

from .models import Document, Source


PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
PMC_OAI = "https://pmc.ncbi.nlm.nih.gov/api/oai/v1/mh/"
CROSSREF = "https://api.crossref.org/works"
PUBMED = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ARXIV = "https://export.arxiv.org/api/query"
ARXIV_SLOT = threading.Lock()
ARXIV_NEXT = 0.0
EVIDENCE_PRIORITY = {"metadata": 0, "abstract": 1, "full_text": 2, "introduction": 3, "user_document": 4}
ISSN = re.compile(r"^([0-9]{4})-?([0-9]{3}[0-9Xx])$")
PMCID = re.compile(r"PMC[0-9]+", re.IGNORECASE)
ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z][a-z.-]*/\d{7})(?:v[1-9]\d*)?", re.IGNORECASE)
PROVIDER_ERRORS = (httpx.HTTPError, ElementTree.ParseError, ValueError, KeyError)


def clean_markup(text: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", text)).split())


def evidence_id(namespace: str, key: str) -> str:
    return f"{namespace}-{hashlib.sha256(key.encode()).hexdigest()[:14]}"


def evidence_excerpt(text: str, query: str, limit: int = 10_000) -> str:
    if len(text) <= limit:
        return text
    terms = {word.lower() for word in re.findall(r"[\w-]{4,}", query)}
    windows = [text[index:index + 2500] for index in range(0, len(text), 2300)]
    scored = [
        (len(set(re.findall(r"[\w-]{4,}", section.lower())) & terms), index)
        for index, section in enumerate(windows)
    ]
    indices = sorted(index for _, index in sorted(scored, key=lambda item: (-item[0], item[1]))[:4])
    return "\n…\n".join(windows[index] for index in indices)[:limit]


def normalize_issn(value: str) -> str:
    match = ISSN.fullmatch(value.strip())
    return f"{match[1]}-{match[2].upper()}" if match else ""


def normalize_doi(value: str) -> str:
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value.strip(), flags=re.I)
    return unquote(value).casefold()


def journal_key(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", value.casefold()))


def matches_journal(source: Source, journal: str) -> bool:
    if issn := normalize_issn(journal):
        return issn in {normalize_issn(value) for value in source.issns}
    return journal_key(journal) in {
        journal_key(value) for value in (source.journal, source.journal_abbreviation) if value
    }


def xml_text(node: ElementTree.Element | None) -> str:
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def introduction_and_abstract(xml: bytes) -> tuple[str, str]:
    article = ElementTree.fromstring(xml)
    introduction = ""
    for section in article.findall(".//{*}body/{*}sec"):
        title = xml_text(section.find("{*}title")).casefold()
        title = re.sub(r"^\s*\d+(?:\.\d+)*[.\s):–-]+", "", title).strip(" .:")
        section_types = {item.strip() for item in section.get("sec-type", "").casefold().split("|")}
        if title in {"introduction", "intro", "引言", "绪论", "前言"} or section_types & {"intro", "introduction"}:
            introduction = "\n\n".join(
                text for paragraph in section.findall("{*}p") if (text := xml_text(paragraph))
            )
            if introduction:
                break
    abstract = article.find(".//{*}article-meta/{*}abstract")
    if abstract is None:
        return introduction, ""
    paragraphs = [text for paragraph in abstract.findall(".//{*}p") if (text := xml_text(paragraph))]
    return introduction, "\n\n".join(paragraphs) or xml_text(abstract)


def jats_full_text(xml: bytes) -> str:
    root = ElementTree.fromstring(xml)
    article = root if root.tag.rsplit("}", 1)[-1] == "article" else root.find(".//{*}article")
    if article is None or not xml_text(article.find("{*}body")):
        return ""

    def blocks(node):
        tag = node.tag.rsplit("}", 1)[-1]
        if tag == "table":
            for row in node.findall(".//{*}tr"):
                yield " | ".join(xml_text(cell) for cell in row)
        elif tag in {"p", "title", "article-title", "label", "mixed-citation", "element-citation"}:
            yield xml_text(node)
        else:
            if node.text and node.text.strip():
                yield node.text.strip()
            for child in node:
                yield from blocks(child)
                if child.tail and child.tail.strip():
                    yield child.tail.strip()

    return "\n\n".join(block for block in blocks(article) if block.strip())


def arxiv_pdf_url(source: Source) -> str:
    identifier = source.arxiv_id
    if not identifier and source.doi.lower().startswith("10.48550/arxiv."):
        identifier = source.doi[len("10.48550/arxiv."):]
    elif not identifier and source.url:
        try:
            url = urlsplit(source.url)
        except ValueError:
            return ""
        if url.hostname in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
            _, section, identifier = url.path.partition("/abs/")
            if not section:
                _, _, identifier = url.path.partition("/pdf/")
            identifier = identifier.removesuffix(".pdf")
    return f"https://arxiv.org/pdf/{identifier}" if ARXIV_ID.fullmatch(identifier) else ""


def acl_id(doi: str) -> str:
    match = re.fullmatch(r"10\.(?:18653|3115)/(?:v1/)?([a-z0-9.-]+)", doi, re.IGNORECASE)
    return match[1].lower() if match else ""


def conference_pdf_urls(source: Source) -> list[str]:
    if identifier := acl_id(source.doi):
        return [f"https://aclanthology.org/{identifier}.pdf"]
    if source.doi.startswith("10.1145/"):
        return [f"https://dl.acm.org/doi/pdf/{quote(source.doi, safe='/')}"]
    return []


def merge_source(first: Source, second: Source) -> Source:
    def priority(source: Source) -> tuple[int, int]:
        return EVIDENCE_PRIORITY[source.evidence_type], len(source.evidence)

    best = max((first, second), key=priority)
    fields = {
        key: getattr(first, key) or getattr(second, key)
        for key in ("doi", "pmid", "pmcid", "journal", "journal_abbreviation", "authors", "year", "publication_date",
                    "publication_type", "pages", "arxiv_id")
    }
    if first.arxiv_id and second.publication_type not in {"", "posted-content"}:
        for key in ("journal", "year", "publication_date", "publication_type", "pages"):
            fields[key] = getattr(second, key) or fields[key]
    return first.model_copy(update={
        **fields,
        "id": evidence_id("ref", fields["doi"]) if fields["doi"] else first.id,
        "issns": list(dict.fromkeys(first.issns + second.issns)),
        "evidence": best.evidence,
        "evidence_type": best.evidence_type,
        "evidence_url": best.evidence_url,
    })


class Literature:
    def __init__(
        self,
        client: httpx.AsyncClient,
        mode: str,
        documents: list[Document],
        journals: list[str] | None = None,
    ):
        self.client = client
        self.mode = mode
        self.documents = documents
        self.journals = list(dict.fromkeys(journal.strip() for journal in journals or [] if journal.strip()))
        if mode == "corpus" and self.journals:
            raise ValueError("Journal filters require online literature search.")
        self.requests = asyncio.Semaphore(6)
        self.arxiv_cache: dict[str, list[Source]] = {}

    async def get(self, url: str, params: dict | None = None) -> httpx.Response:
        async with self.requests:
            response = await self.client.get(url, params=params)
            response.raise_for_status()
            return response

    async def find(self, queries: list[str], *, survey: bool = False) -> list[Source]:
        distinct = list(dict.fromkeys(query.strip()[:350] for query in queries if query.strip()))
        context = " ".join(distinct)
        sources = {}
        for document in self.documents:
            item = Source(
                id=evidence_id("doc", document.name + "\n" + document.text),
                title=document.name,
                evidence=evidence_excerpt(document.text, context),
                evidence_type="user_document",
            )
            sources[item.id] = item
        if self.mode == "corpus":
            return list(sources.values())
        if not distinct:
            raise ValueError("Provide at least one nonempty search query.")

        requests = [provider(query, journal) for query in distinct for journal in (self.journals or [""])
                    for provider in (self.pmc, self.crossref)]
        if survey and not self.journals:
            requests.append(self.arxiv(distinct))
            requests.extend(self.crossref(query, journal_articles=True) for query in distinct)
        results = await asyncio.gather(*requests, return_exceptions=True)
        successful = [result for result in results if isinstance(result, list)]
        if not successful:
            raise RuntimeError("All requested literature search providers failed.")
        best: dict[str, Source] = {}
        rows = (
            (row for group in zip_longest(*successful) for row in group if row is not None)
            if survey or len(self.journals) > 1 else
            (row for group in successful for row in group)
        )
        for row in rows:
            best[row.id] = merge_source(best[row.id], row) if row.id in best else row
        for identity, row in list(best.items())[:48 if survey else 12]:
            sources[identity] = row
        return list(sources.values())

    async def arxiv(self, queries: list[str]) -> list[Source]:
        global ARXIV_NEXT
        expressions = []
        for query in queries:
            terms = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9-]*", query)
            if terms:
                expressions.append("(" + " AND ".join(f'all:"{term}"' for term in terms[:8]) + ")")
        expression = " OR ".join(expressions)
        if not expression:
            return []
        while not ARXIV_SLOT.acquire(blocking=False):
            await asyncio.sleep(0.1)
        try:
            if expression in self.arxiv_cache:
                return self.arxiv_cache[expression]
            await asyncio.sleep(max(0, ARXIV_NEXT - time.monotonic()))
            ARXIV_NEXT = time.monotonic() + 3
            response = await self.get(ARXIV, {"search_query": expression, "max_results": 15, "sortBy": "relevance"})
            records = []
            for entry in ElementTree.fromstring(response.content).findall("{*}entry"):
                url = entry.findtext("{*}id", "").replace("http://", "https://", 1)
                identifier = urlsplit(url).path.removeprefix("/abs/")
                if not ARXIV_ID.fullmatch(identifier):
                    continue
                doi = normalize_doi(entry.findtext("{*}doi", ""))
                date = entry.findtext("{*}published", "")[:10]
                abstract = xml_text(entry.find("{*}summary"))
                records.append(Source(
                    id=evidence_id("ref", doi or f"10.48550/arxiv.{re.sub(r'v[0-9]+$', '', identifier)}"),
                    title=xml_text(entry.find("{*}title")), authors=", ".join(
                        xml_text(author.find("{*}name")) for author in entry.findall("{*}author")
                    ),
                    arxiv_id=identifier, doi=doi, year=date[:4], publication_date=date,
                    journal="arXiv", publication_type="posted-content", url=url,
                    evidence=abstract, evidence_type="abstract" if abstract else "metadata", evidence_url=url,
                ))
        finally:
            ARXIV_SLOT.release()
        # arXiv may carry the DOI of the published version. Resolve it before applying venue filters.
        published = await asyncio.gather(
            *(self.lookup_crossref(item.doi) for item in records if item.doi and not item.doi.startswith("10.48550/")),
            return_exceptions=True,
        )
        verified = {item.doi: item for item in published if isinstance(item, Source)}
        enriched = [merge_source(item, verified[item.doi]) if item.doi in verified else item for item in records]
        self.arxiv_cache[expression] = enriched
        return enriched

    async def pmc(self, query: str, journal: str = "") -> list[Source]:
        if journal:
            issn = normalize_issn(journal)
            escaped = journal.replace("\\", "\\\\").replace('"', '\\"')
            field = "ISSN" if issn else "JOURNAL"
            query = f'({query}) AND {field}:"{issn or escaped}"'
        response = await self.get(
            f"{PMC}/search", {"query": query, "format": "json", "resultType": "core", "pageSize": 4}
        )
        rows = response.json().get("resultList", {}).get("result", [])
        sources = [self.pmc_source(row) for row in rows]
        sources = [source for source in sources if not journal or matches_journal(source, journal)]
        # Bound full-text requests to one selected open-access article per query.
        open_ids = {str(row.get("pmcid", "")).upper() for row in rows if row.get("isOpenAccess") == "Y"}
        for source in sources:
            if source.pmcid in open_ids:
                await self.add_open_text(source)
                break
        for source in sources:
            source.evidence = evidence_excerpt(source.evidence, query)
        return sources

    @staticmethod
    def pmc_source(row: dict) -> Source:
        abstract = clean_markup(row.get("abstractText") or "")
        doi = normalize_doi(row.get("doi") or "")
        archive_id = f"{row['source']}/{row['id']}"
        pmid = str(row.get("pmid") or (row["id"] if row["source"] == "MED" else ""))
        journal = (row.get("journalInfo") or {}).get("journal") or {}
        url = f"https://europepmc.org/article/{archive_id}"
        return Source(
            id=evidence_id("ref", doi or archive_id),
            title=clean_markup(row.get("title") or archive_id),
            authors=row.get("authorString") or "",
            year=row.get("pubYear") or "",
            publication_date=row.get("firstPublicationDate") or "",
            publication_type="posted-content" if row["source"] == "PPR" else "journal-article" if journal else "",
            doi=doi,
            pmid=pmid,
            pmcid=str(row.get("pmcid") or "").upper(),
            journal=journal.get("title") or row.get("journalTitle") or "",
            journal_abbreviation=journal.get("medlineAbbreviation") or journal.get("isoabbreviation") or "",
            issns=list(dict.fromkeys(value for value in (
                journal.get("issn"), journal.get("essn"), journal.get("eissn"), row.get("journalIssn"),
            ) if value)),
            url=f"https://doi.org/{doi}" if doi else url,
            evidence=abstract,
            evidence_type="abstract" if abstract else "metadata",
            evidence_url=url if abstract else "",
        )

    async def crossref(self, query: str, journal: str = "", *, journal_articles: bool = False) -> list[Source]:
        params = {
            "query.bibliographic": query,
            "rows": 16 if journal_articles else 4,
            "select": "DOI,title,author,published,abstract,container-title,short-container-title,ISSN,type,page",
        }
        if issn := normalize_issn(journal):
            params["filter"] = f"issn:{issn}"
        elif journal:
            params["query.container-title"] = journal
            if "," not in journal:
                params["filter"] = f"container-title:{journal}"
        if journal_articles:
            params["filter"] = ",".join(filter(None, (params.get("filter"), "type:journal-article")))
        response = await self.get(CROSSREF, params)
        sources = [self.crossref_source(row) for row in response.json()["message"]["items"]]
        sources = [source for source in sources if not journal or matches_journal(source, journal)]
        if journal_articles:
            from .survey_venues import publication_screen

            sources.sort(key=lambda source: publication_screen(source)[0] != "core")
        for source in sources:
            source.evidence = evidence_excerpt(source.evidence, query)
        return sources

    @staticmethod
    def crossref_source(row: dict) -> Source:
        doi = normalize_doi(row["DOI"])
        abstract = clean_markup(row.get("abstract") or "")
        date_parts = ((row.get("published") or {}).get("date-parts") or [[]])[0]
        publication_date = "-".join(str(part).zfill(2) for part in date_parts if part is not None)
        return Source(
            id=evidence_id("ref", doi),
            title=clean_markup((row.get("title") or [doi])[0]),
            authors=", ".join(
                " ".join(word for word in (author.get("given"), author.get("family") or author.get("name")) if word)
                for author in row.get("author", [])
            ),
            year=publication_date.split("-", 1)[0],
            publication_date=publication_date,
            publication_type=row.get("type") or "",
            pages=row.get("page") or "",
            doi=doi,
            journal=(row.get("container-title") or [""])[0],
            journal_abbreviation=(row.get("short-container-title") or [""])[0],
            issns=row.get("ISSN") or [],
            url=f"https://doi.org/{doi}",
            evidence=abstract,
            evidence_type="abstract" if abstract else "metadata",
            evidence_url=f"https://doi.org/{doi}" if abstract else "",
        )

    async def pubmed(self, *, doi: str = "", pmid: str = "") -> Source | None:
        ids = [pmid] if pmid else []
        if doi:
            response = await self.get(f"{PUBMED}/esearch.fcgi", {
                "db": "pubmed", "retmode": "json", "retmax": 5,
                "term": f'"{doi}"[aid]',
            })
            ids = response.json()["esearchresult"]["idlist"]
        if not ids:
            return None
        response = await self.get(f"{PUBMED}/efetch.fcgi", {
            "db": "pubmed", "retmode": "xml", "id": ",".join(ids),
        })
        for record in ElementTree.fromstring(response.content).findall(".//PubmedArticle"):
            source = self.pubmed_source(record)
            if (pmid and source.pmid == pmid) or (doi and source.doi == doi):
                return source
        return None

    @staticmethod
    def pubmed_source(record: ElementTree.Element) -> Source:
        ids = {node.get("IdType"): xml_text(node) for node in record.findall("./PubmedData/ArticleIdList/ArticleId")}
        article = record.find("./MedlineCitation/Article")
        if article is None:
            raise ValueError("PubMed record does not contain article metadata.")
        pmid = record.findtext("./MedlineCitation/PMID", "")
        doi = normalize_doi(ids.get("doi") or article.findtext("./ELocationID[@EIdType='doi']", ""))
        abstract = []
        for paragraph in article.findall("./Abstract/AbstractText"):
            text = xml_text(paragraph)
            if text:
                label = paragraph.get("Label")
                abstract.append(f"{label}: {text}" if label else text)
        url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        return Source(
            id=evidence_id("ref", doi or f"MED/{pmid}"),
            title=xml_text(article.find("./ArticleTitle")) or pmid,
            authors=", ".join(
                author.findtext("CollectiveName")
                or " ".join(part for part in (author.findtext("ForeName"), author.findtext("LastName")) if part)
                for author in article.findall("./AuthorList/Author")
            ),
            year=article.findtext("./Journal/JournalIssue/PubDate/Year")
            or article.findtext("./ArticleDate/Year", ""),
            doi=doi,
            pmid=pmid,
            pmcid=(ids.get("pmc") or "").upper(),
            journal=article.findtext("./Journal/Title", ""),
            journal_abbreviation=article.findtext("./Journal/ISOAbbreviation", ""),
            issns=list(dict.fromkeys(value for value in (
                *[xml_text(node) for node in article.findall("./Journal/ISSN")],
                record.findtext("./MedlineCitation/MedlineJournalInfo/ISSNLinking"),
            ) if value)),
            url=f"https://doi.org/{doi}" if doi else url,
            evidence="\n\n".join(abstract),
            evidence_type="abstract" if abstract else "metadata",
            evidence_url=url if abstract else "",
        )

    async def add_open_text(self, source: Source, *, use_pmc_fallback: bool = False) -> None:
        if not PMCID.fullmatch(source.pmcid):
            return
        try:
            response = await self.get(f"{PMC}/{source.pmcid}/fullTextXML")
            introduction, abstract = introduction_and_abstract(response.content)
        except PROVIDER_ERRORS:
            introduction, abstract = "", ""
        if use_pmc_fallback and not introduction and not abstract:
            try:
                response = await self.get(PMC_OAI, {
                    "verb": "GetRecord", "metadataPrefix": "pmc",
                    "identifier": f"oai:pubmedcentral.nih.gov:{source.pmcid[3:]}",
                })
                introduction, abstract = introduction_and_abstract(response.content)
            except PROVIDER_ERRORS:
                return
        if introduction or (abstract and not source.evidence):
            source.evidence = introduction or abstract
            source.evidence_type = "introduction" if introduction else "abstract"
            source.evidence_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{source.pmcid}/"

    async def get_full_text(self, source: Source) -> tuple[str, str]:
        for pdf_url in [arxiv_pdf_url(source), *conference_pdf_urls(source)]:
            if not pdf_url:
                continue
            import fitz

            try:
                response = await self.get(pdf_url)
                with fitz.open(stream=response.content, filetype="pdf") as document:
                    pages = [page.get_text().strip() for page in document]
                if pages and all(pages):
                    return "\n\n".join(f"[Page {index}]\n{page}" for index, page in enumerate(pages, 1)), pdf_url
            except (httpx.HTTPError, RuntimeError, ValueError):
                pass
        pmcid = source.pmcid
        if not PMCID.fullmatch(pmcid) and (source.doi or source.pmid):
            try:
                record = await self.lookup_pmc(source.doi, source.pmid)
                pmcid = record.pmcid if record else ""
            except PROVIDER_ERRORS:
                return "", ""
        if not PMCID.fullmatch(pmcid):
            return "", ""
        endpoints = [
            (f"{PMC}/{pmcid}/fullTextXML", None),
            (PMC_OAI, {
                "verb": "GetRecord", "metadataPrefix": "pmc",
                "identifier": f"oai:pubmedcentral.nih.gov:{pmcid[3:]}",
            }),
        ]
        for url, params in endpoints:
            try:
                response = await self.get(url, params)
                if text := jats_full_text(response.content):
                    return text, f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
            except PROVIDER_ERRORS:
                continue
        return "", ""

    async def lookup_crossref(self, doi: str) -> Source | None:
        response = await self.get(f"{CROSSREF}/{quote(doi, safe='')}")
        source = self.crossref_source(response.json()["message"])
        return source if source.doi == doi else None

    async def lookup_pmc(self, doi: str, pmid: str) -> Source | None:
        query = f'EXT_ID:{pmid} AND SRC:MED' if pmid else f'DOI:"{doi}"'
        response = await self.get(f"{PMC}/search", {
            "query": query, "format": "json", "resultType": "core", "pageSize": 4,
        })
        for row in response.json().get("resultList", {}).get("result", []):
            source = self.pmc_source(row)
            if (pmid and source.pmid == pmid) or (doi and source.doi == doi):
                return source
        return None

    async def get_article(self, *, doi: str = "", pmid: str = "") -> Source:
        """Get an article's open introduction or original abstract by exact DOI or PMID."""
        doi, pmid = normalize_doi(doi), pmid.strip()
        if bool(doi) == bool(pmid):
            raise ValueError("Provide exactly one DOI or PMID.")
        if doi and not re.fullmatch(r"10\.[0-9]{4,9}/[^\s\"\\]+", doi):
            raise ValueError("Invalid DOI.")
        if pmid and not re.fullmatch(r"[0-9]+", pmid):
            raise ValueError("Invalid PMID. Provide its numeric PubMed identifier.")

        if doi:
            results = await asyncio.gather(
                self.pubmed(doi=doi), self.lookup_crossref(doi), return_exceptions=True,
            )
        else:
            results = await asyncio.gather(self.pubmed(pmid=pmid), return_exceptions=True)
            if isinstance(results[0], Source) and results[0].doi and not results[0].evidence:
                results.extend(await asyncio.gather(
                    self.lookup_crossref(results[0].doi), return_exceptions=True,
                ))
        sources = [result for result in results if isinstance(result, Source)]
        if not any(source.pmcid for source in sources):
            try:
                if fallback := await self.lookup_pmc(doi, pmid):
                    sources.append(fallback)
            except PROVIDER_ERRORS:
                pass
        if not sources:
            if any(
                isinstance(result, Exception)
                and not (isinstance(result, httpx.HTTPStatusError) and result.response.status_code == 404)
                for result in results
            ):
                raise RuntimeError("Article lookup did not succeed. Retry if an upstream provider is unavailable.")
            raise ValueError("No article found for the supplied DOI or PMID.")

        article = sources[0]
        for other in sources[1:]:
            article = merge_source(article, other)
        await self.add_open_text(article, use_pmc_fallback=True)
        return article
