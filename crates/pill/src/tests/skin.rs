use crate::skin::{Colourway, ContrastColours, PillSkin, Rgb, Theme};

const LIGHT_AND_DARK: [bool; 2] = [false, true];

fn every_skin() -> impl Iterator<Item = (Theme, bool, Colourway, PillSkin)> {
    Theme::ALL.into_iter().flat_map(|theme| {
        LIGHT_AND_DARK.into_iter().flat_map(move |dark| {
            Colourway::ALL
                .into_iter()
                .map(move |colourway| (theme, dark, colourway, PillSkin::new(theme, dark, Some(colourway))))
        })
    })
}

/// The contrast ratio of two colours by the web's accessibility guidelines.
fn contrast(first: Rgb, second: Rgb) -> f64 {
    let luminance = |colour: Rgb| {
        let [red, green, blue] = colour.map(|channel| {
            let value = f64::from(channel) / 255.0;
            if value <= 0.03928 { value / 12.92 } else { ((value + 0.055) / 1.055).powf(2.4) }
        });
        0.2126 * red + 0.7152 * green + 0.0722 * blue
    };
    let (first, second) = (luminance(first), luminance(second));
    (first.max(second) + 0.05) / (first.min(second) + 0.05)
}

#[test]
fn the_tick_on_every_finish_button_is_readable() {
    for (theme, dark, colourway, skin) in every_skin() {
        let case = format!("{theme:?} {dark} {colourway:?}");
        assert!(contrast(skin.finish, skin.finish_glyph) >= 4.5, "{case}");
        assert!(contrast(skin.finish_hover, skin.finish_glyph) >= 4.5, "{case}");
    }
}

#[test]
fn the_bars_and_the_label_stand_out_from_the_pill_in_every_colourway() {
    for (theme, dark, colourway, skin) in every_skin() {
        let case = format!("{theme:?} {dark} {colourway:?}");
        assert!(contrast(skin.wave, skin.fill) >= 3.0, "{case}");
        assert!(contrast(skin.label, skin.fill) >= 4.5, "{case}");
    }
}

#[test]
fn each_colourway_has_its_own_bars_and_everywhere_but_in_default_the_same_finish_button() {
    let waves = |theme, dark| {
        let of = |skin: &(Theme, bool, Colourway, PillSkin)| (skin.0, skin.1) == (theme, dark);
        let mut waves: Vec<Rgb> = every_skin().filter(of).map(|skin| skin.3.wave).collect();
        waves.sort();
        waves.dedup();
        waves
    };
    for theme in Theme::ALL {
        for dark in LIGHT_AND_DARK {
            assert_eq!(waves(theme, dark).len(), Colourway::ALL.len());
        }
    }
    for (theme, dark, _, skin) in every_skin() {
        if theme == Theme::Default {
            let neutral = PillSkin::new(theme, dark, Some(Colourway::Green));
            assert_eq!(skin.finish, neutral.finish);
            assert_eq!(skin.finish_hover, neutral.finish_hover);
            assert_eq!(skin.finish_glyph, neutral.finish_glyph);
        } else {
            assert_eq!(skin.wave, skin.finish);
        }
    }
}

#[test]
fn glass_stays_neutral_in_every_colourway_and_material_tints_its_surfaces() {
    for dark in LIGHT_AND_DARK {
        let fills = |theme| {
            let mut fills = Colourway::ALL.map(|colourway| PillSkin::new(theme, dark, Some(colourway)).fill);
            fills.sort();
            fills
        };
        assert_eq!(fills(Theme::Glass), [PillSkin::new(Theme::Glass, dark, None).fill; 5]);
        assert!(fills(Theme::Material).windows(2).all(|pair| pair[0] != pair[1]));
    }
}

#[test]
fn each_theme_starts_in_its_own_colourway() {
    for (theme, colourway) in [
        (Theme::Default, Colourway::Ink),
        (Theme::Glass, Colourway::Ink),
        (Theme::Material, Colourway::Ink),
        (Theme::Paper, Colourway::Green),
    ] {
        for dark in LIGHT_AND_DARK {
            assert_eq!(PillSkin::new(theme, dark, None), PillSkin::new(theme, dark, Some(colourway)));
        }
    }
    assert_eq!(PillSkin::new(Theme::Paper, false, None).finish, [4, 120, 87]);
    assert_eq!(PillSkin::new(Theme::Glass, true, None).finish, [78, 161, 255]);
    assert_eq!(PillSkin::new(Theme::Material, false, None).finish, [81, 82, 193]);
}

#[test]
fn an_unknown_name_is_the_default_theme_or_no_colourway() {
    for unknown in ["neon", "", "Glass", "Ink blue 🖋"] {
        assert_eq!(Theme::named(unknown), Theme::Default);
        assert_eq!(Colourway::named(unknown), None);
    }
}

#[test]
fn in_a_contrast_theme_no_colour_but_its_own_is_used_and_nothing_is_see_through() {
    let desert = ContrastColours {
        window: [255, 250, 239],
        text: [61, 61, 61],
        highlight: [144, 57, 9],
        highlight_text: [255, 245, 227],
    };
    let own = [desert.window, desert.text, desert.highlight, desert.highlight_text];
    for (_, _, _, plain) in every_skin() {
        let skin = plain.in_contrast(desert);
        let [red, green, blue, alpha] = skin.border;
        let used = [
            skin.fill,
            [red, green, blue],
            skin.button,
            skin.button_hover,
            skin.finish,
            skin.finish_hover,
            skin.glyph,
            skin.finish_glyph,
            skin.label,
            skin.warning,
            skin.wave,
            skin.shimmer,
        ];
        assert!(used.iter().all(|colour| own.contains(colour)));
        assert_eq!((alpha, skin.fill_alpha, skin.glass), (255, 255, false));
        assert_eq!(skin.roundness, plain.roundness);
    }
}

#[test]
fn a_solid_glass_pill_is_opaque_and_any_other_skin_is_left_as_it_is() {
    let glass = PillSkin::new(Theme::Glass, true, None);
    let solid = glass.without_glass();
    assert_eq!((solid.glass, solid.fill_alpha, solid.fill), (false, 250, glass.fill));
    let paper = PillSkin::new(Theme::Paper, false, Some(Colourway::Ink));
    assert_eq!(paper.without_glass(), paper);
}
