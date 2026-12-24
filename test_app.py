import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import app

fact = "Apollo 11 landed on the Moon in 1969."
wrong = "Apollo 11 landed on the Moon in 1982."


class Tests(unittest.TestCase):
    def test_split_abbreviations(self):
        sentences = [
            "Dr. Smith moved to Paris in 2010.",
            "Jane stayed in Berlin.",
            "U.S. policy changed in 2020.",
            "Try fruit, e.g. apples.",
        ]
        self.assertEqual(app.split(" ".join(sentences)), sentences)

    def test_split_keeps_sentence_and_explicit_breaks(self):
        self.assertEqual(app.split("Go! Why? Us. Them."), ["Go!", "Why?", "Us.", "Them."])
        self.assertEqual(app.split("Dr.\nSmith; U.S.\npolicy"), ["Dr.", "Smith", "U.S.", "policy"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            app.audit(dict(source="", draft=fact))

    @patch("app.generate")
    def test_blank_question(self, generate):
        for question in ("", "   ", "\t\n"):
            with self.subTest(question=question), self.assertRaisesRegex(
                ValueError, "question"
            ):
                app.audit(dict(source=fact, draft=question, ask=True))
        generate.assert_not_called()

    def test_unrelated(self):
        self.assertEqual(
            app.audit(dict(source=fact, draft="Cats sleep."))["answer"], ""
        )

    def test_exact(self):
        self.assertEqual(app.check(fact, [fact], False)["verdict"], "Supported")
        self.assertEqual(app.check(wrong, [fact], False)["verdict"], "Unknown")

    @patch("app.infer", return_value=(0.01, 0.98, 0.01))
    def test_numeric_support(self, _):
        for claim, passage, expected in [
            ("1,000", "1000", "Supported"),
            ("3.5", "3.50", "Supported"),
            (".50", "0.5", "Supported"),
            ("-0.5", "-.50", "Supported"),
            ("5.0", ".5", "Unknown"),
            ("-.5", ".5", "Unknown"),
            ("1,234,567.00", "1234567", "Supported"),
            ("1,000", "1,001", "Unknown"),
            ("3.50", "3.51", "Unknown"),
            ("3.5", "3 and 5", "Unknown"),
            ("-3.5", "3.5", "Unknown"),
            ("3.5000000000000001", "3.5", "Unknown"),
            ("1000", "1,00", "Unknown"),
        ]:
            with self.subTest(claim=claim, passage=passage):
                result = app.check(
                    f"The total was {claim} in 2010.",
                    [f"The total was {passage} in 2010."],
                    True,
                )
                self.assertEqual(result["verdict"], expected)

    @patch("app.load")
    def test_long_passage_does_not_abort_other_claims(self, load):
        import numpy as np

        def encode(pair):
            size = sum(len(text.split()) for text in pair) + 3
            return SimpleNamespace(
                ids=[0] * size, attention_mask=[1] * size, type_ids=[0] * size
            )

        session, tokenizer = MagicMock(), MagicMock()
        load.return_value = session, tokenizer
        tokenizer.encode.side_effect = encode
        session.get_inputs.return_value = [SimpleNamespace(name="input_ids")]
        session.run.return_value = [np.array([[0.0, 10.0, 0.0]])]

        long_passage = "orchids grow in the greenhouse " * 110 + "during winter."
        out = app.audit(
            dict(
                source=long_passage + " " + fact,
                draft="Orchids grow during winter. Apollo 11 landed in 1969.",
            )
        )

        first, second = out["rows"]
        self.assertEqual(first["verdict"], "Unknown")
        self.assertEqual(
            first["evidence"],
            [dict(text=long_passage, label="Unknown", score=None, exact=False)],
        )
        self.assertEqual(second["verdict"], "Supported")
        self.assertEqual(out["answer"], second["claim"])
        session.run.assert_called_once()

    @patch("app.urllib.request.urlopen")
    def test_generation_contract(self, call):
        response = MagicMock()
        response.read.return_value = json.dumps(
            dict(done=True, response=json.dumps(dict(claim=fact, answer="1969")))
        )
        call.return_value.__enter__.return_value = response
        self.assertEqual(
            app.audit(dict(source=fact, draft="When?", ask=True))["answer"], fact
        )

    @unittest.skipUnless(
        (app.MODEL / "model_quantized.onnx").exists(), "download model first"
    )
    def test_nli(self):
        source = "The Apollo 11 mission landed on the Moon in 1969."
        rows = app.audit(dict(source=source, draft=fact + " " + wrong))["rows"]
        self.assertEqual([r["verdict"] for r in rows], ["Supported", "Contradicted"])

    @unittest.skipUnless(
        (app.MODEL / "model_quantized.onnx").exists(), "download model first"
    )
    def test_conflict(self):
        out = app.audit(dict(source=fact + " " + wrong, draft=fact))
        self.assertEqual(out["rows"][0]["verdict"], "Conflict")
        self.assertEqual(out["answer"], "")

    def test_schema(self):
        for item in [
            None,
            [],
            dict(source=fact, draft=fact, ask="true"),
            dict(source=123, draft=fact),
        ]:
            with self.assertRaises(ValueError):
                app.audit(item)

    @patch("app.generate", return_value=(fact, "1982"))
    def test_missing_span(self, _):
        out = app.audit(dict(source=fact, draft="When?", ask=True))
        self.assertEqual((out["answer"], out["short_answer"]), ("", ""))

    @patch("app.generate", return_value=("", ""))
    def test_abstention(self, _):
        self.assertFalse(app.audit(dict(source=fact, draft="Who?", ask=True))["answer"])

    @patch("app.urllib.request.urlopen", side_effect=TimeoutError)
    def test_timeout(self, _):
        with self.assertRaises(app.UpstreamError):
            app.generate("When?", fact)

    def test_routes(self):
        import io

        import server

        for method, path, body, origin, expected in [
            ("GET", "/health", b"", "local", 200),
            ("GET", "/health", b"", "https://untrusted.example", 403),
            ("POST", "/audit", b"bad", "local", 400),
            ("POST", "/audit", b"{}", "local", 400),
            ("GET", "/missing", b"", "local", 404),
        ]:
            host = f"localhost:{server.port}"
            env = dict(
                PATH_INFO=path,
                REQUEST_METHOD=method,
                CONTENT_TYPE="application/json",
                HTTP_HOST=host,
                HTTP_ORIGIN="http://" + host if origin == "local" else origin,
            )
            env["wsgi.input"] = io.BytesIO(body)
            start = MagicMock()
            server.handle(env, start)
            self.assertEqual(int(start.call_args.args[0][:3]), expected)

    def test_corrupt_model(self):
        from integrity import verify
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "tokenizer.json").write_text("{}")
            with self.assertRaises(RuntimeError):
                verify(Path(d))

    def test_rate_limit(self):
        import server, collections

        with (
            patch.object(server, "recent", collections.deque()),
            patch("server.time.monotonic", return_value=100) as now,
        ):
            for _ in range(60):
                self.assertTrue(server.allowed())
            self.assertFalse(server.allowed())
            now.return_value = 161
            self.assertTrue(server.allowed())

    @patch("app.urllib.request.urlopen")
    def test_truncated(self, call):
        reply = call.return_value.__enter__.return_value
        reply.read.return_value = json.dumps(
            dict(done=True, done_reason="length", response="{}")
        )
        with self.assertRaises(app.UpstreamError):
            app.generate("When?", fact)
