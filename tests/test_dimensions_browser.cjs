const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

test("Forge blur preserves Ideogram's 16px grid and delegates after a model switch", () => {
    let focusin;
    class NumberInput {
        type = "number";
        min = "256";
        max = "8192";
        step = "16";
        value = "2160";
        get valueAsNumber() { return Number(this.value); }
        closest() { return true; }
        dispatchEvent(event) { assert.equal(event.type, "input"); }
        onblur() { this.value = String(Math.round(this.valueAsNumber / 64) * 64); }
    }
    const file = path.join(__dirname, "../javascript/ideogram_dimensions.js");
    vm.runInNewContext(fs.readFileSync(file, "utf8"), {
        HTMLInputElement: NumberInput, Event,
        document: {addEventListener: (_, fn) => { focusin = fn; }},
    });
    const input = new NumberInput();
    focusin({target: input});
    input.onblur();
    assert.equal(input.value, "2160");
    input.value = "1555";
    input.onblur();
    assert.equal(input.value, "1552");
    input.max = "2048";
    input.step = "64";
    input.onblur();
    assert.equal(input.value, "1536");
});
