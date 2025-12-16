import { app } from "../../scripts/app.js";

app.registerExtension({
	name: "ComfyUI.VideoEssentials.ImageBatchMulti",
	async beforeRegisterNodeDef(nodeType, nodeData, app) {
		if (nodeData.name === "ImageBatchMulti") {
			const onConnectionsChange = nodeType.prototype.onConnectionsChange;
			nodeType.prototype.onConnectionsChange = function (type, index, connected, link_info) {
				if (onConnectionsChange) {
					onConnectionsChange.apply(this, arguments);
				}
                
                // Only handle input connections (type 1 is input)
                if (type !== 1) return;

                // Find the last input that looks like an image input
                let lastImageInputIndex = -1;
                if (this.inputs) {
                    for (let i = this.inputs.length - 1; i >= 0; i--) {
                        if (this.inputs[i].name.startsWith("images_")) {
                            lastImageInputIndex = i;
                            break;
                        }
                    }
                }
                
                if (lastImageInputIndex !== -1) {
                    const lastImageInput = this.inputs[lastImageInputIndex];
                    if (lastImageInput.link !== null) {
                        // Add new input
                        // We need to find the max index to ensure unique names
                        let maxIndex = 0;
                        for (const inp of this.inputs) {
                            if (inp.name.startsWith("images_")) {
                                const parts = inp.name.split("_");
                                if (parts.length > 1) {
                                    const num = parseInt(parts[1]);
                                    if (!isNaN(num) && num > maxIndex) maxIndex = num;
                                }
                            }
                        }
                        this.addInput(`images_${maxIndex + 1}`, "IMAGE");
                    }
                }
                
                // Cleanup empty slots at the end
                while(this.inputs && this.inputs.length > 0) {
                    const len = this.inputs.length;
                    const last = this.inputs[len-1];
                    
                    // Only remove if it's an auto-generated image input
                    if (!last.name.startsWith("images_")) break;
                    
                    // Don't remove if it's the only one (or we want to keep at least images_1 and images_2?)
                    // Let's keep at least 2 slots if possible, or just 1 empty slot.
                    // The logic "if last is empty and second last is empty" implies we keep 1 empty slot.
                    
                    const imageInputs = this.inputs.filter(i => i.name.startsWith("images_"));
                    if (imageInputs.length <= 2) break; // Keep at least 2
                    
                    if (last.link === null) {
                        // Check previous image input
                        let prevImageInputIndex = -1;
                        for (let i = len - 2; i >= 0; i--) {
                            if (this.inputs[i].name.startsWith("images_")) {
                                prevImageInputIndex = i;
                                break;
                            }
                        }
                        
                        if (prevImageInputIndex !== -1) {
                            const prev = this.inputs[prevImageInputIndex];
                            if (prev.link === null) {
                                this.removeInput(len-1);
                                continue;
                            }
                        }
                    }
                    break;
                }
			};
		}
	},
});
