"""Unit tests for Vietnamese text normalization and story chunking."""

from app.text_processor import int_to_vietnamese, normalize_vietnamese_text, split_into_chunks


def test_int_to_vietnamese_basic():
    assert int_to_vietnamese(0) == "không"
    assert int_to_vietnamese(5) == "năm"
    assert int_to_vietnamese(15) == "mười lăm"
    assert int_to_vietnamese(21) == "hai mươi mốt"
    assert int_to_vietnamese(24) == "hai mươi tư"
    assert int_to_vietnamese(105) == "một trăm lẻ năm"
    assert int_to_vietnamese(2026) == "hai nghìn không trăm hai mươi sáu"


def test_normalize_vietnamese_text():
    raw = "Chương 12: Lúc 14:30 ngày 05/09/2026, anh ấy chạy 10 km/h với 50% sức lực."
    norm = normalize_vietnamese_text(raw)
    assert "mười hai" in norm
    assert "mười bốn giờ ba mươi phút" in norm
    assert "ngày năm tháng chín năm hai nghìn không trăm hai mươi sáu" in norm
    assert "ki lô mét trên giờ" in norm
    assert "năm mươi phần trăm" in norm


def test_split_into_chunks_preserves_paragraphs_and_limits_length():
    story = (
        "Đêm khuya thanh vắng. Gió thổi qua khe cửa sổ lạnh buốt!\n"
        "Hắn bước chậm rãi vào căn phòng tối om, ánh đèn le lói chiếu lên bức thư cũ kỹ, "
        "nét chữ mờ nhòe nhưng vẫn đủ để đọc rõ từng dòng hồi ức năm xưa."
    )
    chunks = split_into_chunks(story, max_chars=80)
    assert len(chunks) >= 3
    assert chunks[0].paragraph_index == 0
    assert chunks[-1].paragraph_index == 1
    assert all(len(c.text) <= 80 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_ellipsis_and_quotes_cleanup():
    assert normalize_vietnamese_text("Xin chào...") == "Xin chào."
    assert normalize_vietnamese_text("...Một lúc sau.") == "Một lúc sau."
    assert normalize_vietnamese_text("Sao... vậy?") == "Sao, vậy?"
    assert normalize_vietnamese_text("Anh ấy...đi rồi.") == "Anh ấy, đi rồi."
    assert normalize_vietnamese_text('Hắn nói: "..."') == "Hắn nói."
    assert normalize_vietnamese_text("Nghe hay quá [cười]...") == "Nghe hay quá [cười]."

    chunks = split_into_chunks('...\n"..."\nSao... vậy?\n"Không thể nào..." Hắn thì thầm.')
    assert [c.normalized_text for c in chunks] == [
        "Sao, vậy?",
        "Không thể nào.",
        "Hắn thì thầm.",
    ]
