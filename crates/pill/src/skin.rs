//! The pill's and the notice's colours and corners in each theme and colourway.

pub type Rgb = [u8; 3];

/// Everything that differs between two pills of the same shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PillSkin {
    pub fill: Rgb,
    pub fill_alpha: u8,
    pub border: [u8; 4],
    pub button: Rgb,
    pub button_hover: Rgb,
    pub finish: Rgb,
    pub finish_hover: Rgb,
    pub glyph: Rgb,
    pub finish_glyph: Rgb,
    pub label: Rgb,
    pub warning: Rgb,
    pub wave: Rgb,
    pub shimmer: Rgb,
    /// A pale fill, which the sweep across it darkens instead of lifting.
    pub light: bool,
    /// The corner radius as a share of half the height: 1 is a capsule.
    pub roundness: f64,
    /// Tints a frosted copy of what is behind it.
    pub glass: bool,
    /// A thicker border, and one round every button.
    pub contrast: bool,
    /// Only ever jumps to its next shape and place, and nothing sweeps across it.
    pub still: bool,
}

/// The colours of a Windows contrast theme that the pill uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContrastColours {
    pub window: Rgb,
    pub text: Rgb,
    pub highlight: Rgb,
    pub highlight_text: Rgb,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Theme {
    #[default]
    Default,
    Glass,
    Material,
    Paper,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colourway {
    Green,
    Terracotta,
    Ink,
    Plum,
    Graphite,
}

impl Theme {
    pub const ALL: [Theme; 4] = [Theme::Default, Theme::Glass, Theme::Material, Theme::Paper];

    /// The theme saved as `name`; an unknown one is the default theme.
    pub fn named(name: &str) -> Theme {
        match name {
            "glass" => Theme::Glass,
            "material" => Theme::Material,
            "paper" => Theme::Paper,
            _ => Theme::Default,
        }
    }

    /// The colourway it comes in until another is picked.
    pub fn own_colourway(self) -> Colourway {
        match self {
            Theme::Paper => Colourway::Green,
            _ => Colourway::Ink,
        }
    }
}

impl Colourway {
    pub const ALL: [Colourway; 5] =
        [Colourway::Green, Colourway::Terracotta, Colourway::Ink, Colourway::Plum, Colourway::Graphite];

    pub fn named(name: &str) -> Option<Colourway> {
        match name {
            "green" => Some(Colourway::Green),
            "terracotta" => Some(Colourway::Terracotta),
            "ink" => Some(Colourway::Ink),
            "plum" => Some(Colourway::Plum),
            "graphite" => Some(Colourway::Graphite),
            _ => None,
        }
    }
}

/// The accent and the text on it.
type Inked = (Rgb, Rgb);
/// Light, then dark.
type Accent = [Inked; 2];

const WHITE: Rgb = [255, 255, 255];

const DEFAULT_DARK: PillSkin = PillSkin {
    fill: [12, 12, 14],
    fill_alpha: 250,
    border: [255, 255, 255, 26],
    button: [58, 58, 62],
    button_hover: [82, 82, 88],
    finish: [255, 255, 255],
    finish_hover: [222, 222, 226],
    glyph: [255, 255, 255],
    finish_glyph: [10, 10, 12],
    label: [236, 236, 240],
    warning: [251, 191, 36],
    wave: [52, 211, 153],
    shimmer: [4, 120, 87],
    light: false,
    roundness: 1.0,
    glass: false,
    contrast: false,
    still: false,
};
const DEFAULT_LIGHT: PillSkin = PillSkin {
    fill: [255, 255, 255],
    fill_alpha: 250,
    border: [0, 0, 0, 30],
    button: [241, 241, 243],
    button_hover: [226, 226, 230],
    finish: [24, 24, 27],
    finish_hover: [63, 63, 70],
    glyph: [24, 24, 27],
    finish_glyph: [255, 255, 255],
    label: [24, 24, 27],
    warning: [180, 83, 9],
    wave: [4, 120, 87],
    shimmer: [167, 243, 208],
    light: true,
    roundness: 1.0,
    glass: false,
    contrast: false,
    still: false,
};
const GLASS_DARK: PillSkin = PillSkin {
    fill: [28, 28, 30],
    fill_alpha: 125,
    border: [255, 255, 255, 46],
    button: [72, 72, 76],
    button_hover: [94, 94, 100],
    finish: [78, 161, 255],
    finish_hover: [122, 184, 255],
    glyph: [245, 245, 247],
    finish_glyph: [4, 17, 31],
    label: [245, 245, 247],
    warning: [255, 194, 97],
    wave: [78, 161, 255],
    shimmer: [52, 84, 128],
    light: false,
    roundness: 1.0,
    glass: true,
    contrast: false,
    still: false,
};
const GLASS_LIGHT: PillSkin = PillSkin {
    fill: [250, 250, 252],
    fill_alpha: 150,
    border: [0, 0, 0, 34],
    button: [234, 234, 238],
    button_hover: [220, 220, 226],
    finish: [0, 102, 204],
    finish_hover: [0, 88, 176],
    glyph: [29, 29, 31],
    finish_glyph: [255, 255, 255],
    label: [29, 29, 31],
    warning: [180, 83, 9],
    wave: [0, 102, 204],
    shimmer: [200, 222, 246],
    light: true,
    roundness: 1.0,
    glass: true,
    contrast: false,
    still: false,
};
const MATERIAL_DARK: PillSkin = PillSkin {
    fill: [33, 35, 47],
    fill_alpha: 250,
    border: [0, 0, 0, 0],
    button: [53, 57, 97],
    button_hover: [67, 72, 120],
    finish: [174, 184, 254],
    finish_hover: [196, 205, 255],
    glyph: [226, 228, 237],
    finish_glyph: [35, 33, 104],
    label: [226, 228, 237],
    warning: [238, 186, 112],
    wave: [174, 184, 254],
    shimmer: [77, 83, 151],
    light: false,
    roundness: 0.67,
    glass: false,
    contrast: false,
    still: false,
};
const MATERIAL_LIGHT: PillSkin = PillSkin {
    fill: [230, 233, 247],
    fill_alpha: 250,
    border: [0, 0, 0, 0],
    button: [220, 224, 246],
    button_hover: [209, 216, 255],
    finish: [81, 82, 193],
    finish_hover: [96, 100, 213],
    glyph: [24, 26, 36],
    finish_glyph: [255, 255, 255],
    label: [24, 26, 36],
    warning: [174, 103, 0],
    wave: [81, 82, 193],
    shimmer: [188, 196, 255],
    light: true,
    roundness: 0.67,
    glass: false,
    contrast: false,
    still: false,
};
const PAPER_DARK: PillSkin = PillSkin {
    fill: [35, 32, 28],
    fill_alpha: 250,
    border: [68, 61, 52, 255],
    button: [52, 47, 41],
    button_hover: [68, 61, 52],
    finish: [224, 144, 107],
    finish_hover: [232, 165, 133],
    glyph: [236, 229, 216],
    finish_glyph: [29, 20, 16],
    label: [236, 229, 216],
    warning: [231, 178, 100],
    wave: [224, 144, 107],
    shimmer: [86, 58, 44],
    light: false,
    roundness: 0.5,
    glass: false,
    contrast: false,
    still: false,
};
const PAPER_LIGHT: PillSkin = PillSkin {
    fill: [255, 253, 248],
    fill_alpha: 250,
    border: [221, 212, 194, 255],
    button: [242, 237, 227],
    button_hover: [228, 220, 203],
    finish: [154, 75, 44],
    finish_hover: [176, 88, 58],
    glyph: [29, 26, 22],
    finish_glyph: [255, 250, 243],
    label: [29, 26, 22],
    warning: [154, 91, 16],
    wave: [154, 75, 44],
    shimmer: [240, 214, 196],
    light: true,
    roundness: 0.5,
    glass: false,
    contrast: false,
    still: false,
};

// In the order of `Colourway::ALL`.
const DEFAULT_ACCENTS: [Accent; 5] = [
    [([4, 120, 87], [255, 255, 255]), ([52, 211, 153], [4, 36, 26])],
    [([176, 74, 34], [255, 255, 255]), ([240, 148, 108], [42, 18, 8])],
    [([37, 99, 235], [255, 255, 255]), ([59, 123, 246], [255, 255, 255])],
    [([142, 58, 130], [255, 255, 255]), ([224, 154, 210], [44, 15, 39])],
    [([82, 82, 91], [255, 255, 255]), ([212, 212, 216], [24, 24, 27])],
];
const GLASS_ACCENTS: [Accent; 5] = [
    [([24, 118, 50], [255, 255, 255]), ([48, 209, 88], [3, 35, 12])],
    [([169, 72, 27], [255, 255, 255]), ([255, 157, 112], [43, 17, 5])],
    [([0, 102, 204], [255, 255, 255]), ([78, 161, 255], [4, 17, 31])],
    [([137, 68, 171], [255, 255, 255]), ([211, 140, 255], [35, 10, 48])],
    [([93, 93, 98], [255, 255, 255]), ([199, 199, 204], [29, 29, 31])],
];
const PAPER_ACCENTS: [Accent; 5] = [
    [([4, 120, 87], [255, 255, 255]), ([52, 211, 153], [4, 36, 26])],
    [([154, 75, 44], [255, 250, 243]), ([224, 144, 107], [29, 20, 16])],
    [([42, 82, 136], [255, 255, 255]), ([143, 181, 232], [12, 26, 44])],
    [([125, 58, 112], [255, 255, 255]), ([216, 155, 200], [42, 15, 36])],
    [([70, 72, 77], [255, 255, 255]), ([203, 199, 191], [27, 26, 24])],
];

/// Material grows every tone from a seed: its hue, a scale on each tone's chroma and the light
/// accent's lightness.
const MATERIAL_SEEDS: [(f64, f64, f64); 5] =
    [(163.0, 0.54, 0.47), (42.0, 0.75, 0.5), (278.0, 1.0, 0.5), (335.0, 0.85, 0.5), (265.0, 0.08, 0.48)];

impl PillSkin {
    /// The pill in `theme`, in its own colourway unless another is given.
    pub fn new(theme: Theme, dark: bool, colourway: Option<Colourway>) -> PillSkin {
        let colourway = colourway.unwrap_or(theme.own_colourway());
        let (skin, drawn_in, accents) = match (theme, dark) {
            (Theme::Default, true) => (DEFAULT_DARK, Some(Colourway::Green), &DEFAULT_ACCENTS),
            (Theme::Default, false) => (DEFAULT_LIGHT, Some(Colourway::Green), &DEFAULT_ACCENTS),
            (Theme::Glass, true) => (GLASS_DARK, Some(Colourway::Ink), &GLASS_ACCENTS),
            (Theme::Glass, false) => (GLASS_LIGHT, Some(Colourway::Ink), &GLASS_ACCENTS),
            (Theme::Paper, true) => (PAPER_DARK, None, &PAPER_ACCENTS),
            (Theme::Paper, false) => (PAPER_LIGHT, None, &PAPER_ACCENTS),
            (Theme::Material, true) => return MATERIAL_DARK.in_material(true, colourway),
            (Theme::Material, false) => return MATERIAL_LIGHT.in_material(false, colourway),
        };
        if drawn_in == Some(colourway) {
            return skin;
        }
        let accent = accents[colourway as usize][usize::from(dark)];
        if theme == Theme::Default {
            // Its finish button stays neutral in every colourway.
            return PillSkin { wave: accent.0, shimmer: skin.shimmer_of(accent.0), ..skin };
        }
        skin.with_accent(accent)
    }

    fn shimmer_of(&self, accent: Rgb) -> Rgb {
        mixed(accent, self.fill, if self.light { 0.82 } else { 0.65 })
    }

    fn with_accent(self, (accent, ink): Inked) -> PillSkin {
        // Away from the text on it, so that only gets easier to read.
        let away = if self.light { [0, 0, 0] } else { WHITE };
        PillSkin {
            finish: accent,
            finish_hover: mixed(accent, away, 0.14),
            finish_glyph: ink,
            wave: accent,
            shimmer: self.shimmer_of(accent),
            ..self
        }
    }

    fn in_material(self, dark: bool, colourway: Colourway) -> PillSkin {
        if colourway == Colourway::Ink {
            return self;
        }
        let (hue, scale, lightness) = MATERIAL_SEEDS[colourway as usize];
        let tone = |lightness, chroma: f64| oklch(lightness, chroma * scale, hue);
        let (surfaces, accent) = if dark {
            let text = tone(0.92, 0.012);
            let surfaces = PillSkin {
                fill: tone(0.26, 0.022),
                button: tone(0.36, 0.07),
                button_hover: tone(0.42, 0.08),
                glyph: text,
                label: text,
                ..self
            };
            (surfaces, (tone(0.8, 0.1), tone(0.3, 0.12)))
        } else {
            let text = tone(0.22, 0.02);
            let surfaces = PillSkin {
                fill: tone(0.935, 0.02),
                button: tone(0.91, 0.03),
                button_hover: tone(0.89, 0.06),
                glyph: text,
                label: text,
                ..self
            };
            (surfaces, (tone(lightness, 0.17), WHITE))
        };
        surfaces.with_accent(accent)
    }

    /// A glass skin made solid, for when Windows can't show through it; any other as it is.
    pub fn without_glass(self) -> PillSkin {
        if !self.glass {
            return self;
        }
        PillSkin { glass: false, fill_alpha: 250, ..self }
    }

    /// Its shape in the four colours of a Windows contrast theme and no others, all solid.
    pub fn in_contrast(self, colours: ContrastColours) -> PillSkin {
        let ContrastColours { window, text, highlight, highlight_text } = colours;
        let sum = |colour: Rgb| colour.iter().map(|&channel| u32::from(channel)).sum::<u32>();
        PillSkin {
            fill: window,
            fill_alpha: 255,
            border: [text[0], text[1], text[2], 255],
            button: window,
            button_hover: window,
            finish: highlight,
            finish_hover: highlight,
            glyph: text,
            finish_glyph: highlight_text,
            label: text,
            warning: text,
            wave: highlight,
            shimmer: window,
            light: sum(window) > sum(text),
            glass: false,
            contrast: true,
            ..self
        }
    }
}

fn mixed(colour: Rgb, other: Rgb, share: f64) -> Rgb {
    std::array::from_fn(|channel| {
        let (from, to) = (f64::from(colour[channel]), f64::from(other[channel]));
        (from + (to - from) * share).round_ties_even() as u8
    })
}

/// An OKLCH colour as 8-bit sRGB, clipped to it, as a browser draws the window's `oklch()`.
fn oklch(lightness: f64, chroma: f64, hue: f64) -> Rgb {
    let (a, b) = (chroma * hue.to_radians().cos(), chroma * hue.to_radians().sin());
    let long = (lightness + 0.3963377774 * a + 0.2158037573 * b).powi(3);
    let medium = (lightness - 0.1055613458 * a - 0.0638541728 * b).powi(3);
    let short = (lightness - 0.0894841775 * a - 1.2914855480 * b).powi(3);
    [
        4.0767416621 * long - 3.3077115913 * medium + 0.2309699292 * short,
        -1.2684380046 * long + 2.6097574011 * medium - 0.3413193965 * short,
        -0.0041960863 * long - 0.7034186147 * medium + 1.7076147010 * short,
    ]
    .map(|channel| {
        let channel = channel.clamp(0.0, 1.0);
        let encoded = if channel <= 0.0031308 { 12.92 * channel } else { 1.055 * channel.powf(1.0 / 2.4) - 0.055 };
        (255.0 * encoded).round_ties_even() as u8
    })
}
