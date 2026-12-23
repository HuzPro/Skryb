import { describe, expect, it } from "vitest";
import { CLASHES, clashOf, endsOnKey, formatCombo, keyCaps, validateBindings } from "./keys";
import type { Binding, BindingAction, BindingMode } from "./types";

const bind = (keys: string, action: BindingAction = "dictate", mode: BindingMode = "toggle"): Binding => ({ keys, mode, action });

describe("key caps", () => {
  it("reads a stored combination the way the keys are labelled", () => {
    expect(formatCombo("ctrl+shift+alt+m")).toBe("Ctrl + Shift + Alt + M");
  });

  it("names mouse buttons in words", () => {
    expect(formatCombo("mouse4")).toBe("Mouse 4");
    expect(formatCombo("mouse5")).toBe("Mouse 5");
    expect(formatCombo("ctrl+mouse_middle")).toBe("Ctrl + Middle mouse");
  });

  it("shows function keys, digits, sides and the Windows key", () => {
    expect(keyCaps("alt_r+f13")).toEqual(["Right Alt", "F13"]);
    expect(keyCaps("ctrl_l+7")).toEqual(["Left Ctrl", "7"]);
    expect(keyCaps("cmd+space")).toEqual(["Win", "Space"]);
    expect(keyCaps("shift_r+cmd_r")).toEqual(["Right Shift", "Right Win"]);
  });

  it("keeps recording while only modifiers are held and finishes on the first other key or button", () => {
    const pressed = ["ctrl", "ctrl+alt", "ctrl+alt+shift_r", "ctrl+alt+shift_r+m"];
    expect(pressed.map(endsOnKey)).toEqual([false, false, false, true]);
    expect(endsOnKey("cmd")).toBe(false);
    expect(endsOnKey("mouse4")).toBe(true);
    expect(endsOnKey("ctrl+f13")).toBe(true);
    expect(endsOnKey(" ")).toBe(false);
  });

  it("shows punctuation keys as the characters they print", () => {
    expect(formatCombo("cmd+shift+f23+quote")).toBe("Win + Shift + F23 + '");
    expect(keyCaps("semicolon+equals+comma+minus+period+slash+backtick+bracket_left+backslash+bracket_right+quote")).toEqual(
      [";", "=", ",", "-", ".", "/", "`", "[", "\\", "]", "'"],
    );
    expect(formatCombo("Ctrl + QUOTE")).toBe("Ctrl + '");
  });

  it("keeps recording after the Copilot key so another key can follow it", () => {
    const pressed = ["cmd", "cmd+shift", "cmd+shift+f23", "cmd+shift+f23+quote"];
    expect(pressed.map(endsOnKey)).toEqual([false, false, false, true]);
    expect(endsOnKey(" CMD + Shift + F23 ")).toBe(false);
    expect(endsOnKey("shift+f23")).toBe(true);
    expect(endsOnKey("ctrl+f23")).toBe(true);
    expect(endsOnKey("f23")).toBe(true);
  });

  it("ignores stray spaces and empty parts", () => {
    expect(formatCombo(" ctrl + a ")).toBe("Ctrl + A");
    expect(formatCombo("")).toBe("");
    expect(keyCaps("ctrl++m")).toEqual(["Ctrl", "M"]);
  });
});

describe("keys other apps already use", () => {
  it("says what Word and Google Docs do with the default shortcut, in any order and on either side", () => {
    for (const combo of ["ctrl+alt+m", "alt+ctrl+m", "ctrl_r+alt+m", "ctrl_l+alt_r+m", " CTRL + Alt + M "]) {
      expect(clashOf(combo)).toBe("Word and Google Docs use this to add a comment.");
    }
  });

  it("names the shortcuts of Windows and of most apps", () => {
    expect(clashOf("cmd_r+h")).toBe("Windows uses this to start its own dictation.");
    expect(clashOf("shift+cmd+s")).toBe("Windows uses this to take a screenshot.");
    expect(clashOf("ctrl+v")).toBe("Most apps use this to paste.");
    expect(clashOf("cmd+l")).toBe("Windows locks your PC with this, and Skryb can’t stop it.");
  });

  it("warns that keys which start other shortcuts will be set off by them", () => {
    for (const combo of ["ctrl+cmd", "ctrl+shift", "ctrl_r+shift_r", "ctrl+alt+shift+cmd"]) {
      expect(clashOf(combo)).toBe("Any longer shortcut that starts with these keys will set this off too.");
    }
  });

  it("says nothing about keys no well known app uses, one with a key more or less, or an empty field", () => {
    for (const combo of ["ctrl_r+m", "ctrl+alt+shift+m", "alt+m", "f13", "mouse4", "cmd+shift+f23+quote", "ctrl", "ctrl+ä", "", " + "]) {
      expect(clashOf(combo)).toBe("");
    }
  });

  it("only lists shortcuts that can be saved", () => {
    expect([...CLASHES.keys()].filter((keys) => validateBindings([bind(keys)]))).toEqual([]);
    expect(CLASHES.size).toBe(25);
  });
});

describe("shortcut validation mirrors the core", () => {
  it("accepts the default shortcuts", () => {
    expect(validateBindings([bind("ctrl+alt+m"), bind("ctrl+alt+c", "copy_last", "press"), bind("ctrl+alt+v", "paste_last", "press")])).toBeNull();
  });

  it("needs at least one dictation shortcut", () => {
    expect(validateBindings([bind("ctrl+alt+v", "paste_last", "press")])).toEqual({ message: "You need at least one shortcut for dictating.", index: -1 });
    expect(validateBindings([])).toEqual({ message: "You need at least one shortcut for dictating.", index: -1 });
  });

  it("refuses a modifier on its own", () => {
    expect(validateBindings([bind("ctrl+alt+m"), bind("shift")])).toEqual({
      message: "Shift needs another key with it. On its own it would go off every time you press it.",
      index: 1,
    });
  });

  it("refuses a key people type with on its own, and nothing else", () => {
    expect(["m", "7", "space"].map((key) => validateBindings([bind(key, "dictate", "hold")])?.message)).toEqual(
      ["M", "7", "Space"].map((cap) => `${cap} on its own would stop you typing it. Add Ctrl, Alt, Shift or Win.`),
    );
    expect(["f9", "ctrl+m", "shift_r+space", "mouse4", "backtick"].map((key) => validateBindings([bind(key)]))).toEqual(Array(5).fill(null));
  });

  it("refuses a key typed twice in one shortcut, even written two ways", () => {
    expect(validateBindings([bind("ctrl+ctrl_l+m")])?.message).toBe("Ctrl + Left Ctrl + M has the same key in it twice.");
  });

  it("names an unknown key the way the core does", () => {
    expect(validateBindings([bind("ctrl+ä")])).toEqual({ message: "Ctrl + Ä can't be a shortcut. Unknown key: ä.", index: 0 });
    expect(validateBindings([bind("ctrl+")])?.message).toBe("Ctrl can't be a shortcut. Unknown key: .");
  });

  it("accepts punctuation keys by name and refuses the character they print, like the core", () => {
    expect(validateBindings([bind("cmd+shift+f23+quote"), bind("ctrl+alt+bracket_left", "copy_last", "press")])).toBeNull();
    expect(validateBindings([bind("ctrl+'")])).toEqual({ message: "Ctrl + ' can't be a shortcut. Unknown key: '.", index: 0 });
  });

  it("refuses the same keys used twice in any order", () => {
    expect(validateBindings([bind("ctrl+alt+m"), bind("alt+ctrl+m", "copy_last", "press")])).toEqual({
      message: "You've used Alt + Ctrl + M twice. Pick different keys for one of them.",
      index: 1,
    });
  });

  it("refuses a shortcut that would also fire a shorter one", () => {
    expect(validateBindings([bind("ctrl+m"), bind("ctrl+m+x", "copy_last", "press")])).toEqual({
      message: "Pressing Ctrl + M + X would also trigger Ctrl + M. Change one of them.",
      index: 1,
    });
  });

  it("lets a longer shortcut share a modifier when the shorter one is not inside it", () => {
    expect(validateBindings([bind("ctrl+a"), bind("ctrl+alt+a", "copy_last", "press")])).toBeNull();
  });

  it("tells the left and right keys apart", () => {
    expect(validateBindings([bind("ctrl+m"), bind("ctrl_r+m", "copy_last", "press"), bind("cmd_r+m", "paste_last", "press")])).toBeNull();
  });

  it("refuses a longer shortcut that ends with a shorter one", () => {
    expect(validateBindings([bind("alt+a"), bind("ctrl+alt+a", "copy_last", "press")])?.message).toBe(
      "Pressing Ctrl + Alt + A would also trigger Alt + A. Change one of them.",
    );
  });

  it("checks twelve hundred distinct shortcuts without a false alarm and finds the one clash", () => {
    const chars = [..."abcdefghijklmnopqrstuvwxyz0123456789"];
    const pairs = chars.flatMap((first, i) => chars.slice(i + 1).map((second) => `${first}+${second}`)).slice(0, 300);
    const bindings = ["ctrl", "alt", "shift", "cmd"].flatMap((modifier) => pairs.map((pair) => bind(`${modifier}+${pair}`)));
    expect(bindings).toHaveLength(1200);
    expect(validateBindings(bindings)).toBeNull();
    expect(validateBindings([...bindings, bind("b+ctrl+a", "copy_last", "press")])).toEqual({
      message: "You've used B + Ctrl + A twice. Pick different keys for one of them.",
      index: 1200,
    });
  });
});
