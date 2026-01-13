from browser.controller import _looks_like_selector


def test_looks_like_selector() -> None:
    assert _looks_like_selector("css=div")
    assert _looks_like_selector("xpath=//div")
    assert _looks_like_selector("//div")
    assert not _looks_like_selector("Search jobs")
