
function run_vehicle_recognition(imageDir, apiKey, testMode)
% RUN_VEHICLE_RECOGNITION  Independent vehicle detection/recognition via OpenAI.
% MATLAB R2024b. No third-party packages required.
%
% Usage:
%   setenv('OPENAI_API_KEY','YOUR_API_KEY');
%   run_vehicle_recognition('C:\path\to\images', [], true)  % one-image test
%   run_vehicle_recognition('C:\path\to\images', [], false) % full batch
%
% Each image is sent in an independent request with identical instructions.
% Completed results are checkpointed to outputDir/results/*.json.
% Rerunning skips successful results; delete a checkpoint to reprocess it.

if nargin < 1 || isempty(imageDir), imageDir = pwd; end
if nargin < 2 || isempty(apiKey), apiKey = getenv('OPENAI_API_KEY'); end
if nargin < 3 || isempty(testMode), testMode = true; end
if isempty(apiKey)
    error('Set OPENAI_API_KEY or pass the API key as the second argument.');
end

% Experiment settings: keep fixed throughout the run.
model = 'gpt-6-astra';
reasoningEffort = 'medium';
promptVersion = 'vehicle-word-v1';
apiUrl = 'https://api.openai.com/v1/responses';
outputDir = fullfile(imageDir, 'vehicle_api_results');
checkDir = fullfile(outputDir, 'results');
if ~exist(checkDir,'dir'), mkdir(checkDir); end

files = dir(fullfile(imageDir, '*.png'));
entries = struct('name',{},'gsd',{},'iteration',{});
for k = 1:numel(files)
    tok = regexp(files(k).name, ...
        '^Varied Military Vehicles\s+([0-9]+(?:\.[0-9]+)?)cm\s+([1-3])\.png$', ...
        'tokens', 'once', 'ignorecase');
    if isempty(tok), continue; end
    entries(end+1) = struct('name', files(k).name, ...
        'gsd',str2double(tok{1}), 'iteration',str2double(tok{2})); %#ok<AGROW>
end
if isempty(entries)
    error('No filenames match the expected GSD/iteration pattern.');
end

[~,ord] = sortrows([[entries.gsd]' [entries.iteration]'], [1 2]);
entries = entries(ord);
if testMode, entries = entries(1); end

instructions = strjoin([ ...
    "Analyze the attached grayscale aerial image independently, using only the information visible in this image."; ...
    "Do not use prior conversations, memory, ground-truth images, or knowledge of previous interpretations. Do not assume any particular number or arrangement of vehicles."; ...
    "The image may contain zero or more vehicles from each of the eight categories."; ...
    "1. Detection"; ...
    "Identify every object that you believe is a vehicle."; ...
    "For each detection:"; ...
    "Assign a unique sequential ID (1, 2, 3, ...)."; ...
    "Report its approximate center coordinates (X, Y) in pixels, measured from the upper-left corner of the supplied image."; ...
    "Classify it as Air, Ground, or Water."; ...
    "Do not classify shadows, pavement markings, or unrelated structures as vehicles."; ...
    "Do not use the expected number of objects to influence detections."; ...
    "Count closely spaced vehicles separately only when there is sufficient visual evidence to distinguish them."; ...
    "2. Recognition"; ...
    "For each detected vehicle, assign exactly one of these eight subcategories:"; ...
    "Air"; ...
    "Bomber: Large fixed-wing aircraft, generally with multiple engines and a large fuselage."; ...
    "Fighter Jet: Smaller fixed-wing military jet, typically with swept or delta wings."; ...
    "Helicopter: Rotary-wing aircraft with identifiable rotor or helicopter fuselage characteristics."; ...
    "Water"; ...
    "Patrol Boat: Military or patrol-type watercraft, generally with an elongated hull and deck structures."; ...
    "Ground"; ...
    "Tank: Tracked armored combat vehicle with a prominent turret and large-caliber main gun barrel. The main gun is the strongest distinguishing feature."; ...
    "Armored / Military Vehicle: Armored vehicle without a clearly identifiable large-caliber tank gun. May have a small machine-gun turret."; ...
    "Missile / Rocket Launcher: Military ground vehicle with a set of multiple parallel launch tubes mounted on the rear portion of the vehicle. The tubes are typically long, cylindrical, and arranged side by side in a rack or launcher assembly. Distinguish these from tank gun barrels (typically one prominent barrel) and utility truck cargo beds. The parallel launchers may be pointed horizontally or toward the viewer."; ...
    "Utility Truck: Military-style transport, logistics, or general-purpose truck without an identifiable heavy weapon system."; ...
    "Important classification rules"; ...
    "Do not classify a vehicle as a tank solely because it is tracked or armored."; ...
    "A small machine-gun turret does not establish that a vehicle is a tank."; ...
    "Do not classify a vehicle as a missile launcher unless launcher hardware is visually supported."; ...
    "When the exact subcategory cannot be determined, use ""Uncertain"" for recognition while retaining the Air/Ground/Water detection classification if possible."; ...
    "If even Air/Ground/Water cannot be determined, use ""Uncertain"" for both."; ...
    "Never infer missing details from expected counts or the arrangement of other vehicles."; ...
    "Return the detections as JSON instead of CSV so the MATLAB script can generate the exact CSV columns GSD_cm,Iteration,ID,X_pixel,Y_pixel,Detection,Recognition."; ...
    "Return ONLY a JSON object with key detections containing an array of objects with numeric x,y and string detection,recognition. Return an empty array if none are detected."; ...
    "Do not compare results with ground truth. Do not calculate accuracy, precision, recall, or detection percentages." ...
], newline);

opts = weboptions('MediaType','application/json', ...
    'RequestMethod','post', ...
    'HeaderFields', ...
        {'Authorization', ['Bearer ' char(apiKey)]}, ...
    'Timeout',300);

fprintf('Found %d matching images; testMode=%d\n', ...
    numel(entries),testMode);

for k = 1:numel(entries)
    e = entries(k);
    [~,stem] = fileparts(e.name);
    checkpoint = fullfile(checkDir, [stem '.json']);

    if exist(checkpoint,'file')
        fprintf('[%d/%d] SKIP %s (checkpoint exists)\n', ...
            k,numel(entries),e.name);
        continue;
    end

    t = datetime('now', 'Format', 'HH:mm:ss');
    timeStr = string(t);
 
    fprintf('%s [%d/%d] %s\n',timeStr,k,numel(entries),e.name);
    imagePath = fullfile(imageDir,e.name);

    fid = fopen(imagePath,'rb');
    if fid < 0, error('Cannot open %s',imagePath); end
    bytes = fread(fid,Inf,'*uint8');
    fclose(fid);

    encoded = matlab.net.base64encode(bytes);
    dataUrl = ['data:image/png;base64,' char(encoded)];

    % Every request has its own instructions and only ONE image.
    content = { ...
        struct('type','input_text','text', ...
            sprintf(['Image filename: %s. ' ...
            'Analyze this image and return detections in JSON.'], ...
            e.name)), ...
        struct('type','input_image', ...
            'image_url',dataUrl,'detail','high') ...
    };

    request = struct( ...
        'model',model, ...
        'reasoning',struct('effort',reasoningEffort), ...
        'instructions',char(instructions), ...
        'input',{{struct('role','user','content',{content})}}, ...
        'max_output_tokens',24000, ...
        'store',false);                                            % this says don't store output

    ok = false;

    for attempt = 1:3
        try
            response = webwrite(apiUrl,request,opts);

            diagnosticPath = fullfile( ...
                outputDir,'last_api_response.json');

            writeTextAtomic(diagnosticPath,jsonencode(response));

            if isfield(response,'status') && ...
                    ~strcmp(char(response.status),'completed')

                detail = '';
                if isfield(response,'incomplete_details') && ...
                        ~isempty(response.incomplete_details)
                    detail = jsonencode(response.incomplete_details);
                end

                error('Response status: %s. Details: %s. Saved: %s', ...
                    char(response.status),detail,diagnosticPath);
            end

            rawText = extractOutputText(response);
            parsed = jsondecode(stripCodeFence(rawText));

            if ~isstruct(parsed) || ~isfield(parsed,'detections')
                error('Response does not contain a detections array.');
            end

            dets = normalizeDetections(parsed.detections);
            imInfo = imfinfo(imagePath);

            for j = 1:numel(dets)
                if dets(j).x < 0 || dets(j).x > imInfo.Width || ...
                   dets(j).y < 0 || dets(j).y > imInfo.Height
                    error('Detection coordinate outside image bounds.');
                end
            end

            record = struct( ...
                'filename',e.name, ...
                'gsd_cm',e.gsd, ...
                'iteration',e.iteration, ...
                'width',imInfo.Width, ...
                'height',imInfo.Height, ...
                'model',model, ...
                'reasoning_effort',reasoningEffort, ...
                'prompt_version',promptVersion, ...
                'detections',dets);

            writeTextAtomic(checkpoint,jsonencode(record));

            fprintf('  Saved %d detections\n',numel(dets));
            ok = true;
            break;

        catch ME
            fprintf(2,'  Attempt %d failed: %s\n', ...
                attempt,ME.message);

            permanent = ...
                contains(ME.message,'No detections JSON') || ...
                contains(ME.message,'Response status:') || ...
                contains(ME.message,'404') || ...
                contains(ME.message,'400') || ...
                contains(ME.message,'401') || ...
                contains(ME.message,'403');

            if permanent, break; end
            if attempt < 3, pause(2^attempt); end
        end
    end

    if ~ok
        fprintf(2,'  FAILED; continue to next image.\n');
    end
end

% Consolidate all checkpoint files, including earlier results.
records = dir(fullfile(checkDir,'*.json'));
rows = cell(0,11);

for k = 1:numel(records)
    r = jsondecode(fileread( ...
        fullfile(checkDir,records(k).name)));

    ds = normalizeDetections(r.detections);

    for j = 1:numel(ds)
        rows(end+1,:) = { ...
            string(r.filename), ...
            r.gsd_cm, ...
            r.iteration, ...
            j, ...
            ds(j).x, ...
            ds(j).y, ...
            string(ds(j).detection), ...
            string(ds(j).recognition), ...
            string(r.model), ...
            string(r.reasoning_effort), ...
            string(r.prompt_version) ...
        }; %#ok<AGROW>
    end
end

names = { ...
    'Filename','GSD_cm','Iteration','ID', ...
    'X_pixel','Y_pixel','Detection','Recognition', ...
    'Model','ReasoningEffort','PromptVersion' ...
};

T = cell2table(rows,'VariableNames',names);

csvPath = fullfile(outputDir,'vehicle_detections.csv');
writetable(T,csvPath);

fprintf('Consolidated CSV: %s\n',csvPath);
fprintf('Checkpoint JSONs also retain zero-detection runs.\n');

end

function textOut = extractOutputText(response)
textOut = findDetectionJSON(response);

if isempty(textOut)
    error(['No detections JSON found in API response. ' ...
           'Inspect last_api_response.json.']);
end
end

function result = findDetectionJSON(value)
result = '';

if iscell(value)
    for i = 1:numel(value)
        result = findDetectionJSON(value{i});
        if ~isempty(result), return; end
    end

elseif isstruct(value)
    for k = 1:numel(value)
        if isfield(value(k),'text')
            result = findDetectionJSON(value(k).text);
            if ~isempty(result), return; end
        end

        fields = fieldnames(value(k));

        for i = 1:numel(fields)
            field = fields{i};
            if strcmp(field,'text'), continue; end

            result = findDetectionJSON(value(k).(field));
            if ~isempty(result), return; end
        end
    end

elseif ischar(value) || ...
        (isstring(value) && isscalar(value))

    candidate = stripCodeFence(char(value));

    if startsWith(candidate,'{')
        try
            parsed = jsondecode(candidate);
            if isstruct(parsed) && ...
                    isfield(parsed,'detections')
                result = candidate;
            end
        catch
            % Not a detections JSON object.
        end
    end
end
end

function s = stripCodeFence(s)
s = strtrim(char(s));
s = regexprep(s,'^```(?:json)?\s*','');
s = regexprep(s,'\s*```$','');
end

function ds = normalizeDetections(ds)
if isempty(ds)
    ds = struct( ...
        'x',{},'y',{}, ...
        'detection',{},'recognition',{});
    return;
end

if iscell(ds)
    ds = [ds{:}];
end

if ~isstruct(ds)
    error('detections must be an array of objects.');
end

allowedD = {'Air','Ground','Water','Uncertain'};
allowedR = { ...
    'Bomber','Fighter Jet','Helicopter', ...
    'Patrol Boat','Tank', ...
    'Armored / Military Vehicle', ...
    'Missile / Rocket Launcher', ...
    'Utility Truck','Uncertain' ...
};

for i = 1:numel(ds)
    if ~isfield(ds(i),'x') || ...
       ~isfield(ds(i),'y') || ...
       ~isfield(ds(i),'detection') || ...
       ~isfield(ds(i),'recognition')
        error('Missing required detection field.');
    end

    if ~isnumeric(ds(i).x) || ...
       ~isscalar(ds(i).x) || ...
       ~isfinite(ds(i).x) || ...
       ~isnumeric(ds(i).y) || ...
       ~isscalar(ds(i).y) || ...
       ~isfinite(ds(i).y)
        error('Invalid coordinates.');
    end

    if ~ismember(char(ds(i).detection),allowedD) || ...
       ~ismember(char(ds(i).recognition),allowedR)
        error('Invalid class label.');
    end
end
end

function writeTextAtomic(path,content)
tmp = [path '.tmp'];

fid = fopen(tmp,'w');
if fid < 0
    error('Cannot create checkpoint file.');
end

fwrite(fid,content,'char');
fclose(fid);

[ok,msg] = movefile(tmp,path,'f');

if ~ok
    error('Checkpoint rename failed: %s',msg);
end
end
