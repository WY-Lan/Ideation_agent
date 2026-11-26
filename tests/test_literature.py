import unittest

import httpx

from coscientist.literature import CROSSREF, PMC, PMC_OAI, PUBMED, Literature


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
  </body>
</article>
"""


class LiteratureTest(unittest.IsolatedAsyncioTestCase):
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
