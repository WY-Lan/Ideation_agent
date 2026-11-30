import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from coscientist.literature import ARXIV, CROSSREF, PMC, PMC_OAI, PUBMED, Literature, arxiv_pdf_url, conference_pdf_urls
from coscientist.models import Source
from coscientist.survey_venues import publication_screen


DOI = "10.1234/example"
PMID = "12345"
PMCID = "PMC12345"
PUBMED_RECORD = b"""
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>12345</PMID>
      <Article>
        <Journal><ISSN>1234-5678</ISSN><Title>Example Journal</Title></Journal>
        <ArticleTitle>A paper about <i>reproducibility</i></ArticleTitle>
        <Abstract><AbstractText Label="OBJECTIVE">An original abstract.</AbstractText></Abstract>
      </Article>
    </MedlineCitation>
    <PubmedData><ArticleIdList>
      <ArticleId IdType="doi">10.1234/example</ArticleId>
      <ArticleId IdType="pmc">PMC12345</ArticleId>
    </ArticleIdList></PubmedData>
  </PubmedArticle>
</PubmedArticleSet>
"""
OPEN_ARTICLE = b"""
<article xmlns="urn:example:jats">
  <front><article-meta><abstract><p>Open archive abstract.</p></abstract></article-meta></front>
  <body>
    <sec><title>1. Introduction</title>
      <p>Introduction with <italic>formatting</italic>.</p>
      <p>A second introductory paragraph.</p>
      <sec><title>Other paper content</title><p>A nested section.</p></sec>
    </sec>
    <sec><title>Methods</title><p>A methods paragraph.</p></sec>
    <sec><title>Results</title><p>A results paragraph.</p>
      <table-wrap><caption><p>A table caption.</p></caption>
        <table><tbody><tr><th>Measure</th><td>42</td></tr></tbody></table>
      </table-wrap>
    </sec>
  </body>
  <back><app><p>An appendix paragraph.</p></app></back>
</article>
"""


class LiteratureTest(unittest.IsolatedAsyncioTestCase):
    async def test_arxiv_search_verifies_published_version_and_keeps_pdf(self):
        doi = "10.1145/1234.5678"
        feed = f"""<feed xmlns='http://www.w3.org/2005/Atom' xmlns:arxiv='http://arxiv.org/schemas/atom'>
        <entry><id>http://arxiv.org/abs/2506.10001v2</id><title>Example reasoning</title>
        <published>2025-06-01T01:00:00Z</published><summary>Original abstract.</summary>
        <arxiv:doi>{doi}</arxiv:doi></entry></feed>"""

        def mock(request):
            if str(request.url).startswith(ARXIV):
                self.assertIn('all:"reasoning"', request.url.params["search_query"])
                return httpx.Response(200, text=feed)
            if request.url.path == f"/works/{doi}":
                return httpx.Response(200, json={"message": {
                    "DOI": doi, "type": "proceedings-article", "page": "100-108",
                    "container-title": ["Proceedings of the ACM International Conference on Multimedia"],
                    "published": {"date-parts": [[2025, 10, 27]]},
                }})
            raise AssertionError(request.url)

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as client:
            literature = Literature(client, "online", [])
            source, = await literature.arxiv(["Example reasoning"])
        self.assertEqual(source.publication_date, "2025-10-27")
        self.assertEqual(arxiv_pdf_url(source), "https://arxiv.org/pdf/2506.10001v2")
        self.assertEqual(publication_screen(source)[:2], ("core", "CCF A（2026 版）"))

    def test_acl_fulltext_resolution_keeps_findings_out_of_core(self):
        source = Source(
            id="fixture", title="Example", doi="10.18653/v1/2026.findings-acl.1",
            journal="Findings of the Association for Computational Linguistics: ACL 2026",
            publication_type="proceedings-article", pages="10-22", evidence_type="abstract",
        )
        self.assertEqual(conference_pdf_urls(source), ["https://aclanthology.org/2026.findings-acl.1.pdf"])
        self.assertEqual(publication_screen(source)[:2], ("supplement", "非正式长文轨道"))

    def test_journal_screen_uses_the_supplied_year_category_and_issn(self):
        journal = Source(id="fixture", title="Example", journal="Example Journal", issns=["12345678"],
                         publication_type="journal-article", evidence_type="abstract")
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "jcr.csv"
            catalog.write_text("issn,quartile,year,category\n1234-5678,Q2,2025,Imaging\n", encoding="utf-8")
            with patch.dict(os.environ, {"COSCIENTIST_JCR_FILE": str(catalog)}):
                self.assertEqual(publication_screen(journal)[:2], ("core", "JCR Q2（2025，Imaging）"))
                self.assertEqual(publication_screen(journal.model_copy(update={"issns": []}))[0], "supplement")

    async def test_crossref_survey_filters_journals_by_type_and_prioritizes_verified_quartiles(self):
        def mock(request):
            self.assertEqual(request.url.params["filter"], "type:journal-article")
            return httpx.Response(200, json={"message": {"items": [
                {"DOI": "10.1234/unranked", "type": "journal-article", "ISSN": ["9999-9999"]},
                {"DOI": DOI, "type": "journal-article", "ISSN": ["1234-5678"]},
            ]}})

        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "jcr.csv"
            catalog.write_text("issn,quartile,year,category\n1234-5678,Q1,2025,Imaging\n", encoding="utf-8")
            with patch.dict(os.environ, {"COSCIENTIST_JCR_FILE": str(catalog)}):
                async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as client:
                    sources = await Literature(client, "online", []).crossref("imaging", journal_articles=True)
        self.assertEqual(sources[0].doi, DOI)

    async def test_arxiv_full_text_reads_every_pdf_page(self):
        import fitz

        with fitz.open() as pdf:
            for passage in ("Methods on the first page.", "Results on the last page."):
                pdf.new_page().insert_text((72, 72), passage)
            pdf_bytes = pdf.tobytes()

        def mock(request):
            self.assertEqual(str(request.url), "https://arxiv.org/pdf/1801.00001v2")
            return httpx.Response(200, content=pdf_bytes)

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as client:
            source = Source(id="fixture", title="Study", doi="10.48550/arXiv.1801.00001v2", evidence_type="abstract")
            full_text, url = await Literature(client, "online", []).get_full_text(source)
        self.assertEqual(url, "https://arxiv.org/pdf/1801.00001v2")
        self.assertIn("[Page 1]\nMethods on the first page.", full_text)
        self.assertIn("[Page 2]\nResults on the last page.", full_text)

    async def test_full_text_reads_body_tables_and_appendix_with_pmc_fallback(self):
        def mock(request):
            url = str(request.url)
            if url == f"{PMC}/{PMCID}/fullTextXML":
                return httpx.Response(200, content=b"<article><front>Abstract only.</front></article>")
            if url.startswith(PMC_OAI):
                return httpx.Response(200, content=b"<OAI-PMH><metadata>" + OPEN_ARTICLE + b"</metadata></OAI-PMH>")
            raise AssertionError(request.url)

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as client:
            source = Source(id="fixture", title="Study", pmcid=PMCID, evidence_type="abstract")
            full_text, url = await Literature(client, "online", []).get_full_text(source)
        self.assertEqual(url, f"https://pmc.ncbi.nlm.nih.gov/articles/{PMCID}/")
        for passage in ("Open archive abstract.", "A methods paragraph.", "A results paragraph.",
                        "A table caption.", "Measure | 42", "An appendix paragraph."):
            self.assertIn(passage, full_text)
        self.assertNotIn("Abstract only.", full_text)

    async def test_lookup_by_doi_prefers_introduction_over_pubmed_and_crossref_abstracts(self):
        def mock(request):
            url = str(request.url)
            if url.startswith(f"{PUBMED}/esearch.fcgi"):
                self.assertEqual(request.url.params["term"], f'"{DOI}"[aid]')
                return httpx.Response(200, json={"esearchresult": {"idlist": [PMID]}})
            if url.startswith(f"{PUBMED}/efetch.fcgi"):
                self.assertEqual(request.url.params["id"], PMID)
                return httpx.Response(200, content=PUBMED_RECORD)
            if url.startswith(CROSSREF):
                return httpx.Response(200, json={"message": {
                    "DOI": DOI, "abstract": "<jats:p>A Crossref abstract.</jats:p>",
                }})
            if url == f"{PMC}/{PMCID}/fullTextXML":
                return httpx.Response(200, content=OPEN_ARTICLE)
            raise AssertionError(request.url)

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as client:
            source = await Literature(client, "online", []).get_article(doi="https://doi.org/10.1234/EXAMPLE")
        self.assertEqual(source.pmid, PMID)
        self.assertEqual(source.journal, "Example Journal")
        self.assertEqual(source.evidence_type, "introduction")
        self.assertEqual(source.evidence, "Introduction with formatting.\n\nA second introductory paragraph.")
        self.assertTrue(source.evidence_url.endswith(f"/{PMCID}/"))

    async def test_lookup_by_pmid_uses_original_abstract_when_there_is_no_introduction(self):
        def mock(request):
            if str(request.url).startswith(f"{PUBMED}/efetch.fcgi"):
                return httpx.Response(200, content=PUBMED_RECORD)
            if str(request.url) == f"{PMC}/{PMCID}/fullTextXML":
                return httpx.Response(200, content=OPEN_ARTICLE.replace(b"1. Introduction", b"Background"))
            raise AssertionError(request.url)

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as client:
            source = await Literature(client, "online", []).get_article(pmid=PMID)
        self.assertEqual(source.evidence_type, "abstract")
        self.assertEqual(source.evidence, "OBJECTIVE: An original abstract.")
        self.assertTrue(source.evidence_url.endswith(f"/{PMID}/"))

    async def test_lookup_falls_back_to_crossref_after_pubmed_error(self):
        def mock(request):
            url = str(request.url)
            if url.startswith(CROSSREF):
                return httpx.Response(200, json={"message": {
                    "DOI": DOI, "abstract": "<jats:p>Crossref abstract.</jats:p>",
                }})
            if url.startswith(PUBMED) or url.startswith(PMC):
                return httpx.Response(503)
            raise AssertionError(request.url)

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as client:
            source = await Literature(client, "online", []).get_article(doi=DOI)
        self.assertEqual(source.evidence_type, "abstract")
        self.assertEqual(source.evidence, "Crossref abstract.")

    async def test_pubmed_central_recovers_open_text_when_europe_pmc_is_unavailable(self):
        def mock(request):
            url = str(request.url)
            if url.startswith(f"{PUBMED}/efetch.fcgi"):
                return httpx.Response(200, content=PUBMED_RECORD)
            if url == f"{PMC}/{PMCID}/fullTextXML":
                return httpx.Response(503)
            if url.startswith(PMC_OAI):
                self.assertEqual(request.url.params["identifier"], "oai:pubmedcentral.nih.gov:12345")
                self.assertEqual(request.url.params["metadataPrefix"], "pmc")
                return httpx.Response(200, content=b"<record>" + OPEN_ARTICLE + b"</record>")
            raise AssertionError(request.url)

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as client:
            source = await Literature(client, "online", []).get_article(pmid=PMID)
        self.assertEqual(source.evidence_type, "introduction")
        self.assertNotIn("A nested section", source.evidence)

    async def test_search_limits_each_provider_to_requested_journals_and_merges_evidence(self):
        observed = set()

        def mock(request):
            params = request.url.params
            url = str(request.url)
            if url.startswith(f"{PMC}/search"):
                observed.add(params["query"])
                return httpx.Response(200, json={"resultList": {"result": [
                    {"source": "MED", "id": PMID, "doi": DOI, "pmcid": PMCID, "isOpenAccess": "Y",
                     "journalInfo": {"journal": {"title": "Example Journal", "issn": "1234-5678"}}},
                    {"source": "MED", "id": "54321", "doi": "10.1234/other", "journalTitle": "Example Journal Methods"},
                ]}})
            if url.startswith(CROSSREF):
                observed.add(params["filter"])
                return httpx.Response(200, json={"message": {"items": [
                    {"DOI": DOI, "container-title": ["Example Journal"], "abstract": "A" * 400},
                    {"DOI": "10.1234/second", "container-title": ["Separate Journal"], "ISSN": ["1000-100X"]},
                    {"DOI": "10.1234/other", "container-title": ["Example Journal Methods"]},
                ]}})
            if url == f"{PMC}/{PMCID}/fullTextXML":
                return httpx.Response(200, content=OPEN_ARTICLE)
            raise AssertionError(request.url)

        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as client:
            sources = await Literature(client, "online", [], ["Example Journal", "1000100x"]).find(["topic"])
        self.assertEqual(
            observed,
            {'(topic) AND JOURNAL:"Example Journal"', '(topic) AND ISSN:"1000-100X"',
             "container-title:Example Journal", "issn:1000-100X"},
        )
        self.assertEqual({source.journal for source in sources}, {"Example Journal", "Separate Journal"})
        self.assertEqual(next(source.evidence_type for source in sources if source.doi == DOI), "introduction")
