// Forge Neo's number-field blur handler rounds to the global resolution step.
// Use the active slider's grid on the four native Ideogram 4.6 controls.
(() => {
    const controls = "#txt2img_width, #txt2img_height, #img2img_width, #img2img_height";
    const installed = new WeakSet();
    document.addEventListener("focusin", ({target: input}) => {
        if (!(input instanceof HTMLInputElement) || input.type !== "number" ||
            !input.closest(controls) || !input.onblur || installed.has(input.onblur)) return;
        const forgeBlur = input.onblur;
        input.onblur = function (event) {
            if (this.min !== "256" || this.max !== "8192" || this.step !== "16" ||
                !Number.isFinite(this.valueAsNumber)) return forgeBlur.call(this, event);
            const snapped = Math.min(8192, Math.max(256, Math.round(this.valueAsNumber / 16) * 16));
            if (snapped !== this.valueAsNumber) {
                this.value = String(snapped);
                this.dispatchEvent(new Event("input", {bubbles: true}));
            }
        };
        installed.add(input.onblur);
    });
})();
