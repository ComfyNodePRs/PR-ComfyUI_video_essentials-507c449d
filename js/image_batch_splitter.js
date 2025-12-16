import { app } from "../../scripts/app.js";

app.registerExtension({
	name: "ComfyUI.VideoEssentials.ImageBatchSplitter",
	async beforeRegisterNodeDef(nodeType, nodeData, app) {
		if (nodeData.name === "ImageBatchSplitter") {
            // Add a readonly widget to display the range info
			const onNodeCreated = nodeType.prototype.onNodeCreated;
			nodeType.prototype.onNodeCreated = function () {
				if (onNodeCreated) {
					onNodeCreated.apply(this, arguments);
				}
                
                // Create a text widget that is readonly
                // Name, Value, Callback, Options
                try {
                    const w = this.addWidget("text", "Ranges", "Waiting for execution...", () => {}, {});
                    if (w) {
                        // Check if inputEl exists before accessing it
                        if (w.inputEl) {
                            w.inputEl.readOnly = true;
                            w.inputEl.style.opacity = 0.6;
                        }
                        // Prevent this widget from being saved in the workflow
                        w.serialize = false;
                    }
                } catch (error) {
                    console.error("Error creating Ranges widget for ImageBatchSplitter", error);
                }
			};

            // Listen for execution results to update the widget
			const onExecuted = nodeType.prototype.onExecuted;
			nodeType.prototype.onExecuted = function (message) {
				if (onExecuted) {
					onExecuted.apply(this, arguments);
				}
                
                if (message && message.text && message.text.length > 0) {
                    const w = this.widgets.find(w => w.name === "Ranges");
                    if (w) {
                        w.value = message.text[0];
                    }
                }
			};
		}
	},
});
