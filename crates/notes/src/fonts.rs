//! Bundled fonts (SIL Open Font License 1.1, see `assets/fonts/*/OFL.txt`).
//!
//! Each face comes twice: the desktop font (OTF/TTF) that Typst embeds (subsetted) in the
//! PDF, and the WOFF2 of the same font for `@font-face` in the HTML.
//!
//! | Theme       | Text                         | Headings / running heads |
//! |-------------|------------------------------|--------------------------|
//! | Renaissance | EB Garamond (Octavio Pardo)  | EB Garamond small caps   |
//! | Textbook    | Source Serif 4 (Adobe)       | Source Sans 3 (Adobe)    |
//! | Modern      | Inter (Rasmus Andersson)     | Inter                    |

use notkara_core::Theme;

/// One font face.
#[derive(Debug, Clone, Copy)]
pub struct Face {
    /// Typographic family name, as Typst and CSS refer to it.
    pub family: &'static str,
    pub weight: u16,
    pub italic: bool,
    /// OpenType data (CFF `.otf` or TrueType `.ttf`).
    pub data: &'static [u8],
    pub woff2: &'static [u8],
}

// `include_bytes!` needs literal paths: the WOFF2 sits next to the desktop font.
macro_rules! face2 {
    ($family:literal, $weight:literal, $italic:literal, $dir:literal, $stem:literal, $ext:literal) => {
        Face {
            family: $family,
            weight: $weight,
            italic: $italic,
            data: include_bytes!(concat!("../assets/fonts/", $dir, "/", $stem, ".", $ext)),
            woff2: include_bytes!(concat!("../assets/fonts/", $dir, "/", $stem, ".woff2")),
        }
    };
}

static RENAISSANCE: [Face; 4] = [
    face2!("EB Garamond", 400, false, "eb-garamond", "EBGaramond-Regular", "otf"),
    face2!("EB Garamond", 400, true, "eb-garamond", "EBGaramond-Italic", "otf"),
    face2!("EB Garamond", 600, false, "eb-garamond", "EBGaramond-SemiBold", "otf"),
    face2!("EB Garamond", 600, true, "eb-garamond", "EBGaramond-SemiBoldItalic", "otf"),
];

static TEXTBOOK: [Face; 7] = [
    face2!("Source Serif 4", 400, false, "source-serif-4", "SourceSerif4-Regular", "otf"),
    face2!("Source Serif 4", 400, true, "source-serif-4", "SourceSerif4-It", "otf"),
    face2!("Source Serif 4", 600, false, "source-serif-4", "SourceSerif4-Semibold", "otf"),
    face2!("Source Serif 4", 600, true, "source-serif-4", "SourceSerif4-SemiboldIt", "otf"),
    face2!("Source Sans 3", 400, false, "source-sans-3", "SourceSans3-Regular", "otf"),
    face2!("Source Sans 3", 400, true, "source-sans-3", "SourceSans3-It", "otf"),
    face2!("Source Sans 3", 600, false, "source-sans-3", "SourceSans3-Semibold", "otf"),
];

static MODERN: [Face; 4] = [
    face2!("Inter", 400, false, "inter", "Inter-Regular", "ttf"),
    face2!("Inter", 400, true, "inter", "Inter-Italic", "ttf"),
    face2!("Inter", 600, false, "inter", "Inter-SemiBold", "ttf"),
    face2!("Inter", 600, true, "inter", "Inter-SemiBoldItalic", "ttf"),
];

/// The faces a theme uses.
pub fn faces(theme: Theme) -> &'static [Face] {
    match theme {
        Theme::Renaissance => &RENAISSANCE,
        Theme::Textbook => &TEXTBOOK,
        Theme::Modern => &MODERN,
    }
}
