//! Sample notes for the demo mode: Polish meeting notes in the shape the tidy-up step writes
//! (## sections, **Speaker:** labels, lists), one of them as long as a two-hour meeting.

/// A short note with the given title.
pub fn short(title: &str) -> String {
    format!(
        "# {title}\n\n\
## Najważniejsze\n\n\
- Termin oddania tekstu przesuwamy na **piątek**.\n\
- Okładka: dwa warianty do wyboru, decyzja w poniedziałek.\n\
- Budżet bez zmian.\n\n\
## Rozmowa\n\n\
**Anna:** Zacznijmy od terminów. Czy piątek jest realny, skoro korekta wraca dopiero w środę?\n\n\
**Piotr:** Jest realny, jeśli korekta nie przyniesie większych zmian. Wstępnie przejrzałem rozdziały \
od trzeciego do szóstego i wyglądają dobrze.\n\n\
**Anna:** Dobrze. W takim razie piątek, a w razie problemów dajemy znać najpóźniej w czwartek rano.\n\n\
## Do zrobienia\n\n\
- [x] Wysłać rozdziały do korekty\n\
- [ ] Przygotować dwa warianty okładki — *Marta*\n\
- [ ] Potwierdzić termin z drukarnią — *Piotr*\n"
    )
}

/// Topics of the long meeting's parts.
const TOPICS: [&str; 8] = [
    "Harmonogram wydania",
    "Redakcja i korekta",
    "Okładka i skład",
    "Promocja",
    "Wersja elektroniczna",
    "Tłumaczenia",
    "Budżet",
    "Spotkania autorskie",
];

/// One part of the long meeting: a discussion between three people.
fn part(n: usize, topic: &str) -> String {
    format!(
        "## {n}. {topic}\n\n\
**Wydawca:** Przejdźmy do punktu „{topic}”. Chciałbym, żebyśmy wyszli z tego spotkania z konkretną \
listą decyzji, a nie tylko z ogólnym wrażeniem, że wszystko jakoś się ułoży. Mamy za sobą kilka \
tygodni pracy i widać już, które elementy idą zgodnie z planem, a które wymagają naszej uwagi.\n\n\
**Autorka:** Zgadzam się. Z mojej strony najważniejsze jest to, żeby zmiany, które wprowadzamy \
teraz, nie rozjechały się z tym, co ustaliliśmy wcześniej. Przy poprzedniej książce poprawki \
spływały z trzech stron naraz i na końcu nikt nie wiedział, która wersja jest właściwa. Dlatego \
proponuję, żeby jedna osoba zbierała wszystkie uwagi i raz w tygodniu odsyłała mi jedną, uporządkowaną \
listę.\n\n\
**Redaktorka:** Mogę to wziąć na siebie. Prowadzę już arkusz z uwagami do rozdziałów, więc \
wystarczy, że dopiszemy tam kolumnę „{topic}” i zaczniemy wpisywać rzeczy na bieżąco. Każda uwaga \
dostanie osobę odpowiedzialną i termin, a w piątki będę wysyłać podsumowanie.\n\n\
**Wydawca:** Świetnie. Jeszcze jedno: nie chcę, żebyśmy obiecywali terminy, których nie dowieziemy. \
Wolę powiedzieć księgarniom o tydzień później niż przesuwać premierę w ostatniej chwili.\n\n\
**Autorka:** To rozsądne. Mam tylko jedną prośbę — żeby przy każdej decyzji było jasno zapisane, \
*dlaczego* ją podjęliśmy. Za pół roku nikt nie będzie pamiętał, skąd wzięła się dana zmiana.\n\n\
> Ustalenie: uwagi zbiera redaktorka, podsumowanie w każdy piątek, powody decyzji zapisujemy w arkuszu.\n\n\
### Decyzje\n\n\
1. Jedna lista uwag, prowadzona przez redaktorkę.\n\
2. Podsumowanie w piątki, do końca dnia.\n\
3. Terminy podajemy z zapasem jednego tygodnia.\n\n"
    )
}

/// A long note: about 15 000 words, like the tidied transcript of a two-hour meeting.
pub fn long(title: &str) -> String {
    let mut s = format!(
        "# {title}\n\n\
*Spotkanie w wydawnictwie, ok. dwie godziny. Obecni: wydawca, autorka, redaktorka.*\n\n\
## Podsumowanie\n\n\
Omówiliśmy plan wydania książki od korekty po spotkania autorskie. Najważniejsze ustalenia:\n\n\
- premiera **w marcu**, zapowiedź w księgarniach w styczniu;\n\
- uwagi do tekstu zbiera *jedna osoba* — redaktorka;\n\
- wersja elektroniczna razem z papierową, audiobook później.\n\n\
| Sprawa | Kto | Termin |\n\
|:--|:--|--:|\n\
| Korekta rozdziałów 1–6 | Redaktorka | 15 stycznia |\n\
| Projekt okładki | Grafik | 22 stycznia |\n\
| Zapowiedź dla księgarń | Wydawca | 31 stycznia |\n\n\
Szczegóły kontraktu: [umowa wydawnicza](https://example.com/umowa).\n\n\
---\n\n"
    );
    let mut n = 1;
    while s.split_whitespace().count() < 15_000 {
        s.push_str(&part(n, TOPICS[(n - 1) % TOPICS.len()]));
        n += 1;
    }
    s.push_str("---\n\n## Na koniec\n\n**Wydawca:** Dziękuję wszystkim. Następne spotkanie za dwa tygodnie, w tym samym składzie.\n");
    s
}

/// A plain transcript (what the transcription step writes before tidying up).
pub fn transcript() -> &'static str {
    "Dobrze, to zaczynamy. Chciałbym dziś omówić plan na najbliższe tygodnie. \
Najpierw terminy, potem okładka, a na koniec budżet.\n"
}

/// A one-page PDF that says `title` (ASCII only), so "Open PDF" has something to open.
pub fn pdf(title: &str) -> Vec<u8> {
    let text: String = title.chars().map(|c| if c.is_ascii_alphanumeric() || c == ' ' { c } else { ' ' }).collect();
    let stream = format!("BT /F1 24 Tf 72 720 Td (Notkara demo: {text}) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_owned(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_owned(),
        format!("<< /Length {} >>\nstream\n{stream}\nendstream", stream.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_owned(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes());
    for o in offsets {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objects.len() + 1).as_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::markdown::{Block, parse, starts_with_speaker};

    #[test]
    fn the_long_note_is_long_and_has_speakers() {
        let note = long("Rozmowa z wydawcą");
        let words = note.split_whitespace().count();
        assert!((15_000..17_000).contains(&words), "{words} words");
        let blocks = parse(&note);
        let speakers = blocks.iter().filter(|b| matches!(b, Block::Paragraph { runs, .. } if starts_with_speaker(runs))).count();
        assert!(speakers > 100, "{speakers} speaker paragraphs");
        assert!(blocks.iter().any(|b| matches!(b, Block::Table { .. })));
    }

    #[test]
    fn the_pdf_looks_like_one() {
        let pdf = pdf("Plan na grudzień");
        assert!(pdf.starts_with(b"%PDF-1.4"));
        assert!(pdf.ends_with(b"%%EOF\n"));
    }
}
