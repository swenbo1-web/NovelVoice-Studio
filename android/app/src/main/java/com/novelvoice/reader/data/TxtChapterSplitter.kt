package com.novelvoice.reader.data

data class SplitTxtResult(
    val title: String,
    val author: String,
    val description: String,
    val chapters: List<Pair<String, String>>,
)

/** Same recognizer as studio/chapter_splitter.py. Chapter IDs follow file order, never printed numbers. */
object TxtChapterSplitter {
    private const val NUM = "[0-9〇○零一二三四五六七八九十百千万萬两兩壹贰叁肆伍陆柒捌玖拾佰仟]{1,12}"
    private const val PREFIX = """^[#*=\-—【\[（(《· ]{0,8}(?:(?:正文|章节目录|作品正文)[:\- ]*)?"""
    private val named = Regex(
        PREFIX + """(?:第\s*$NUM\s*章|第\s*$NUM\s*[节節回卷集部话話篇幕](?=$|[\s:、.·\-—】\])]|第)""" +
            """|chapter\s*[0-9]{1,7}\b|(?:序章?|序言|楔子|尾声|番外|后记|终章)(?:$NUM)?(?=$|[\s:、.·\-—】\])]))""",
        RegexOption.IGNORE_CASE,
    )
    private val bracket = Regex("""^(?:正文\s*)?[【\[]\s*(?:第\s*)?[0-9]{3,7}\s*[】\]]""")
    private val numbered = Regex(
        PREFIX + """([0-9]{1,7}|[〇零一二三四五六七八九十百千万两]{1,9})(?=$|[\s、:】\])章]|\.(?!\d))"""
    )
    private val suffixPrefix = Regex(PREFIX + """(?:第\s*$NUM|[0-9]{1,7}|chapter\s*\d)""", RegexOption.IGNORE_CASE)
    private val titleLine = Regex("""^《(.+?)》$""")
    private val authorLine = Regex("""^作者\s*[:：]\s*(.+)$""")
    private val description = Regex("""^(文案|简介)\s*[:：]\s*(.*)$""")

    // Normalize only the matching key. Do not alter the novel's punctuation or spaces.
    private fun fold(raw: String) = buildString(raw.length) {
        for (c in raw) when (c) {
            in '\uFF01'..'\uFF5E' -> append(c - 0xFEE0)
            '\u3000', '\u00A0' -> append(' ')
            '\uFEFF', '\u200B', '\u200C', '\u200D', '\u2060' -> Unit
            else -> append(c)
        }
    }.trim()

    private fun ordinal(token: String): Int {
        token.toIntOrNull()?.let { return it }
        var value = 0
        var digit = 0
        for (c in token.replace('两', '二').replace('〇', '零')) {
            val unit = when (c) {
                '十' -> 10
                '百' -> 100
                '千' -> 1000
                '万' -> 10000
                else -> 0
            }
            if (unit > 0) {
                value += digit.coerceAtLeast(1) * unit
                digit = 0
            } else digit = digit * 10 + "零一二三四五六七八九".indexOf(c)
        }
        return value + digit
    }

    private fun taggedTitle(raw: String): Pair<String, String>? {
        val end = raw.lastIndexOf(" - ")
        if (end <= 0 || !suffixPrefix.containsMatchIn(fold(raw))) return null
        val split = raw.lastIndexOf(" - ", end - 1)
        if (split <= 0 || split + 3 >= end || end + 3 >= raw.length) return null
        return raw.substring(0, split).trim() to raw.substring(split + 3)
    }

    internal fun repeatedSuffixes(titles: List<String>): Set<String> =
        titles.mapNotNull { taggedTitle(it)?.second }.groupingBy { it }.eachCount().filterValues { it >= 3 }.keys

    internal fun displayTitle(raw: String, suffixes: Set<String>): String =
        if (suffixes.isEmpty()) raw else taggedTitle(raw)?.takeIf { it.second in suffixes }?.first ?: raw

    private fun headings(lines: List<String>, knownSuffixes: Set<String>): Map<Int, String> {
        val heads = mutableMapOf<Int, String>()
        val possible = mutableMapOf<Int, Pair<String, String>>()
        val counts = mutableMapOf<String, Int>()
        val numbers = mutableListOf<Pair<Int, Int>>()
        for ((i, raw) in lines.withIndex()) {
            if (raw.length > 160) continue
            val s = fold(raw)
            if (s.isEmpty()) continue
            // Many TXT exports mix several numbering styles but consistently
            // use "heading - book - author", including on mistyped headings.
            taggedTitle(raw)?.let { pair ->
                possible[i] = pair
                counts[pair.second] = counts.getOrDefault(pair.second, 0) + 1
            }
            if (s.length > 96 || s.last() in "。；;" || s.endsWith("。”")) continue
            if (named.containsMatchIn(s) || bracket.containsMatchIn(s)) {
                heads[i] = raw
            } else if (s.length <= 50) {
                val token = numbered.find(s)?.groupValues?.get(1) ?: continue
                numbers.add(i to ordinal(token))
            }
        }
        // A stand-alone list or a year in prose isn't enough to infer boundaries.
        for (i in 2 until numbers.size) {
            val (a, x) = numbers[i - 2]
            val (b, y) = numbers[i - 1]
            val (c, z) = numbers[i]
            if (y == x + 1 && z == y + 1 && b > a + 1 && c > b + 1) {
                heads[a] = lines[a]
                heads[b] = lines[b]
                heads[c] = lines[c]
            }
        }
        val tagged = possible.filterValues { (_, suffix) -> suffix in knownSuffixes || counts.getValue(suffix) >= 3 }
        for ((i, candidate) in tagged) {
            heads[i] = candidate.first
            // An inner heading from another edition may have a different
            // number. Keep that line in the body of the outer chapter.
            if (i + 1 !in tagged) heads.remove(i + 1)
        }
        return heads
    }

    fun split(text: String, fallbackTitle: String): SplitTxtResult =
        parse(text, fallbackTitle, null, emptySet())

    /** For a stored chapter, text before the first new heading belongs to the old title. */
    internal fun splitStored(text: String, chapterTitle: String, suffixes: Set<String>): List<Pair<String, String>> {
        val title = displayTitle(chapterTitle, suffixes)
        return parse(text, "", title, suffixes).chapters
    }

    private fun parse(text: String, fallbackTitle: String, storedTitle: String?, suffixes: Set<String>): SplitTxtResult {
        val lines = text.splitToSequence('\n', '\r', '\u000C', '\u2028', '\u2029', '\u0085')
            .map { it.trim('\uFEFF').trim() }.filter { it.isNotEmpty() }.toList()
        val heads = headings(lines, suffixes)
        var title = fallbackTitle
        var author = ""
        val desc = mutableListOf<String>()
        var inDesc = false
        var start = 0
        if (storedTitle == null) {
            for (i in 0 until minOf(60, heads.keys.minOrNull() ?: lines.size)) {
                val s = lines[i]
                val t = titleLine.matchEntire(s)
                val a = authorLine.matchEntire(s)
                val d = description.matchEntire(s)
                when {
                    t != null && title == fallbackTitle -> title = t.groupValues[1].trim()
                    a != null && author.isEmpty() -> author = a.groupValues[1].trim()
                    d != null && heads.isNotEmpty() -> {
                        inDesc = true
                        d.groupValues[2].takeIf { it.isNotEmpty() }?.let { desc.add(it) }
                    }
                    s.startsWith("作者自定义标签") || s.startsWith("内容标签") || s.startsWith("搜索关键字") -> inDesc = false
                    inDesc -> desc.add(s)
                    else -> break // Never discard unrecognized text before a late first heading.
                }
                start = i + 1
            }
        }
        val chapters = mutableListOf<Pair<String, String>>()
        var current = storedTitle ?: "序章"
        for (i in heads.keys.sorted()) {
            if (i > start) chapters.add(current to lines.subList(start, i).joinToString("\n"))
            current = heads.getValue(i)
            start = i + 1
        }
        if (start < lines.size) chapters.add(current to lines.subList(start, lines.size).joinToString("\n"))
        if (chapters.isEmpty() && lines.isNotEmpty()) chapters.add((storedTitle ?: "第1节") to lines.joinToString("\n"))
        return SplitTxtResult(title, author, desc.joinToString("\n").trim(), chapters)
    }
}
