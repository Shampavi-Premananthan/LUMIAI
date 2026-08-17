async function handler(req, res) {
  const { handleEvaluationRequest } = await import(
    "../../low-light-image-enhancer-original/bright-image-studio-ui/server/recommendationEvaluator.mjs"
  );

  await handleEvaluationRequest(req, res);
}

module.exports = handler;
module.exports.config = {
  api: {
    bodyParser: {
      sizeLimit: "24mb",
    },
  },
};
