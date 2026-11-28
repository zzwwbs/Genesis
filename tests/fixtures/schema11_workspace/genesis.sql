BEGIN TRANSACTION;
CREATE TABLE artifacts (
                artifact_id TEXT PRIMARY KEY NOT NULL, run_id TEXT NOT NULL,
                payload_ref TEXT NOT NULL REFERENCES objects(digest)
            );
INSERT INTO "artifacts" VALUES('schema11-artifact-1','schema11-run','ac9c4ec68f75b5ac8d972c81d3f8d9286b96abed5a166d547d0e98086f533b50');
INSERT INTO "artifacts" VALUES('schema11-artifact-2','schema11-run','fb083804bf9481473a5fcffef129dc65d91ab459d62b8864819f2e3ddc038da9');
INSERT INTO "artifacts" VALUES('schema11-artifact-3','schema11-run','aaeda396ece97a28fbeabe1a033049ca667e875fb5de27f0fd2d6632b8e41e69');
INSERT INTO "artifacts" VALUES('schema11-artifact-4','schema11-run','ef7d58ae8c253ebc5366cbe267799c93ab86a928881ee6ae314a6671856ef6d8');
INSERT INTO "artifacts" VALUES('schema11-artifact-5','schema11-run','70107867a25b6198f8bc7c1db579299f41a854a5b98cb55f8fae3d27927ad423');
CREATE TABLE checkpoints (
                checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                payload_ref TEXT NOT NULL REFERENCES objects(digest), integrity_hash TEXT NOT NULL
            );
CREATE TABLE events (
                event_id TEXT PRIMARY KEY NOT NULL, run_id TEXT NOT NULL, kind TEXT NOT NULL,
                payload_ref TEXT NOT NULL REFERENCES objects(digest), event_hash TEXT NOT NULL
            , commit_hash TEXT, form TEXT);
INSERT INTO "events" VALUES('schema11-event-1','schema11-run','process_completed','1c73cda3c4a4d3b05ec7fb4c4fcede7954bd8155e421202761fd35f9df17874a','1c73cda3c4a4d3b05ec7fb4c4fcede7954bd8155e421202761fd35f9df17874a','04af2b78fff3d753ed3cae1a8be719df7c3c7963c2caa06abd282d6ef67fedc0','base');
INSERT INTO "events" VALUES('schema11-event-2','schema11-run','process_completed','6647d7ea606527865445ff4083bf4216b5532ce2a98cb69c810713090b3e645a','63d40d39830b3adae708b1bd7599a5dc52179ff4b71a5e8b0c2b526aa0f0b4d5','ff12dc010a83adb64a9d9d08fd16f9fac8fd6747e4c3ee6661156d8258f45dd9','patch');
INSERT INTO "events" VALUES('schema11-event-3','schema11-run','process_completed','6c659753d0e0250149a90b15920f08ad71f72e5a483ee820bf52dc182f0eebbb','99f33c6b649e108988ebaf6d3bd883eae55eb9edc81a5d81a2f63e1a936fe6e7','9d235c59d38cdd6d0202031dd77b234485132d22489945b185fdb7ee673d9c61','patch');
INSERT INTO "events" VALUES('schema11-event-4','schema11-run','process_completed','aee1e90756ecff728205d02016ac447625f2996de61cbd2926c2bac2439a65e5','c7fcaa9ba8f2c6a428b9db09f8bb00dad42c90d039a0d93540ccfb002ebaacf5','88f95a8ffc94bb8a44a30db128ede04e0c874283c5cecf261ee3fe8138cda72a','patch');
INSERT INTO "events" VALUES('schema11-event-5','schema11-run','process_completed','7bd718ad712e62b4d28ae0fe24bcf2f0985c03a8afdc610f9ad2f60670424122','37ad0a550f10139ccf8e2aa9a7e3fc41694874e254e8a47c258fb073eb98d08e','037088ed620242cd5b059eed753a1c0a280705f02b042f2abf1d8045214b331f','patch');
CREATE TABLE experiments (
                experiment_id TEXT PRIMARY KEY NOT NULL, study_id TEXT NOT NULL,
                build_ref TEXT NOT NULL, protocol_hash TEXT NOT NULL,
                created_at TEXT NOT NULL, payload_json TEXT NOT NULL
            , build_hash TEXT
                   REFERENCES study_builds(build_hash));
CREATE TABLE idempotency (
                idempotency_key TEXT PRIMARY KEY NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
CREATE TABLE objects (
                digest TEXT PRIMARY KEY NOT NULL, media_type TEXT NOT NULL,
                size INTEGER NOT NULL
            );
INSERT INTO "objects" VALUES('ac9c4ec68f75b5ac8d972c81d3f8d9286b96abed5a166d547d0e98086f533b50','application/octet-stream',924);
INSERT INTO "objects" VALUES('053b8428f0d51ed0859f2e13642411550f869ea1ef3cbaf04535cfcb8b4b8674','application/octet-stream',1186);
INSERT INTO "objects" VALUES('1c73cda3c4a4d3b05ec7fb4c4fcede7954bd8155e421202761fd35f9df17874a','application/json',713);
INSERT INTO "objects" VALUES('fb083804bf9481473a5fcffef129dc65d91ab459d62b8864819f2e3ddc038da9','application/octet-stream',1824);
INSERT INTO "objects" VALUES('4a8dc310d82bf0113a04aebf16e50bf4967010de38ee9b5f4003c3a67ed6c8dd','application/octet-stream',219);
INSERT INTO "objects" VALUES('6647d7ea606527865445ff4083bf4216b5532ce2a98cb69c810713090b3e645a','application/json',259);
INSERT INTO "objects" VALUES('aaeda396ece97a28fbeabe1a033049ca667e875fb5de27f0fd2d6632b8e41e69','application/octet-stream',2724);
INSERT INTO "objects" VALUES('d884839701a94f724dcb4088538dead3ea83914a8886db6b873508da084ef1b0','application/octet-stream',219);
INSERT INTO "objects" VALUES('6c659753d0e0250149a90b15920f08ad71f72e5a483ee820bf52dc182f0eebbb','application/json',260);
INSERT INTO "objects" VALUES('ef7d58ae8c253ebc5366cbe267799c93ab86a928881ee6ae314a6671856ef6d8','application/octet-stream',3624);
INSERT INTO "objects" VALUES('f929deca0f54eeb896ee6229a199b632993be86ae3d1b6bf47eb68514040fbca','application/octet-stream',1210);
INSERT INTO "objects" VALUES('aee1e90756ecff728205d02016ac447625f2996de61cbd2926c2bac2439a65e5','application/json',261);
INSERT INTO "objects" VALUES('70107867a25b6198f8bc7c1db579299f41a854a5b98cb55f8fae3d27927ad423','application/octet-stream',4524);
INSERT INTO "objects" VALUES('35ab8528000f38271c2381b36492d5069ac7065f1cd7cc4f3b4de6dcbf454ff1','application/octet-stream',220);
INSERT INTO "objects" VALUES('7bd718ad712e62b4d28ae0fe24bcf2f0985c03a8afdc610f9ad2f60670424122','application/json',262);
CREATE TABLE package_versions (
                study_id TEXT NOT NULL, version INTEGER NOT NULL,
                content_hash TEXT NOT NULL, parent_version INTEGER,
                status TEXT NOT NULL, payload_json TEXT NOT NULL, snapshot_digest TEXT,
                PRIMARY KEY(study_id, version)
            );
CREATE TABLE "process_instances" (
                instance_id TEXT PRIMARY KEY NOT NULL,
                run_id TEXT NOT NULL,
                process_id TEXT NOT NULL,
                phase INTEGER NOT NULL,
                attempt INTEGER NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            );
CREATE TABLE run_leases (
                run_id TEXT PRIMARY KEY NOT NULL,
                owner TEXT NOT NULL,
                acquired_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );
CREATE TABLE "runs" (
                run_id TEXT PRIMARY KEY NOT NULL,
                status TEXT NOT NULL,
                version INTEGER NOT NULL,
                experiment_id TEXT,
                payload_json TEXT NOT NULL,
                FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
            );
CREATE TABLE states (
                run_id TEXT NOT NULL, state_version INTEGER NOT NULL,
                payload_ref TEXT NOT NULL REFERENCES objects(digest), form TEXT,
                PRIMARY KEY(run_id, state_version)
            );
INSERT INTO "states" VALUES('schema11-run',1,'053b8428f0d51ed0859f2e13642411550f869ea1ef3cbaf04535cfcb8b4b8674','base');
INSERT INTO "states" VALUES('schema11-run',2,'4a8dc310d82bf0113a04aebf16e50bf4967010de38ee9b5f4003c3a67ed6c8dd','patch');
INSERT INTO "states" VALUES('schema11-run',3,'d884839701a94f724dcb4088538dead3ea83914a8886db6b873508da084ef1b0','patch');
INSERT INTO "states" VALUES('schema11-run',4,'f929deca0f54eeb896ee6229a199b632993be86ae3d1b6bf47eb68514040fbca','base');
INSERT INTO "states" VALUES('schema11-run',5,'35ab8528000f38271c2381b36492d5069ac7065f1cd7cc4f3b4de6dcbf454ff1','patch');
CREATE TABLE studies (
                study_id TEXT PRIMARY KEY NOT NULL, payload_json TEXT NOT NULL
            );
CREATE TABLE study_builds (
                build_hash TEXT PRIMARY KEY NOT NULL,
                study_id TEXT NOT NULL REFERENCES studies(study_id),
                package_version INTEGER NOT NULL,
                package_content_hash TEXT NOT NULL,
                compiler_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY (study_id, package_version)
                    REFERENCES package_versions(study_id, version)
            );
CREATE INDEX events_by_run ON events(run_id);
CREATE INDEX artifacts_by_run ON artifacts(run_id);
DELETE FROM "sqlite_sequence";
COMMIT;
PRAGMA user_version = 11;
