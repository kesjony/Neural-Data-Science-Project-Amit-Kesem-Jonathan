first_mat = load ("data\M6_Male_1.mat");
% 1. Get the list of all parameters (fields) at this level
first_mat_data  = first_mat.data;
first_mat_sesParam  = first_mat.sessionParams;

fieldList_data = fieldnames(first_mat_data);
fieldList_session_parameters  = fieldnames(first_mat_sesParam)
%dlc_files : we have three files with the information about the dlc files ,
%their name and where hey are located 
size_dlcfile = size(first_mat_data.dlcFiles);
first_mat_data.dlcFiles(1);
%spikes_file: meta information about the spikes data , in size 1X1 
first_mat_data.spikesFile(1);
size_spikeFile  = size (first_mat_data.spikesFile);

%timestamp_file : information about the timestamp file , size 1X1
first_mat_data.timeStampFile(1);
size_timestampFile  = size (first_mat_data.timeStampFile);


%raw_vocal_data  now its empty
size_rawVocalizationFile  = size (first_mat_data.rawVocalizationFile);
%raw_video_filed now its empty
size_videoFiles  = size (first_mat_data.videoFiles);

%cells_file : data about the cells , have three fields , ids , depth,spikes
%and brainArea
first_mat_data.cells(1);
size_cells  = size (first_mat_data.cells);

%vocalizationTimes_file : list of af all the time points where there was a
%vocalization , in the size of the number of events
first_mat_data.vocalizationTimes(1)
size_vocalizationTimes  = size (first_mat_data.vocalizationTimes)

%dlcdata : struct with 4 field, 
% t for representing the the time each frame start 
%framesIndex is alist with the indes for each frame 
%names : list with the names of each or the body parts 
%X:dlc vlaues , each row represent diffrent body part 
% and each column
%represent diffrent time point vocalization , in the size of the number of events
first_mat_data.dlcData(1);
size_dlcData  = size (first_mat_data.dlcData);

%spike_count33ms : each row represent diffrent cell ,
% each column represent diffrent time window of 33 ms 
%and each value represent the number of spikes for the specific cell in
%each time frame 
first_mat_data.spikeCounts33ms;
size_spikeCount33ms = size (first_mat_data.spikeCounts33ms);



%spike_count100ms : each row represent diffrent cell ,
% each column represent diffrent time window of 100 ms 
%and each value represent the number of spikes for the specific cell in
%each time frame 
first_mat_data.spikeCounts100ms;
size_spikeCount33ms = size (first_mat_data.spikeCounts100ms);


%% session_param variable
%mouse : have the identifier for the mouse
first_mat_sesParam.mouse
size_mouse = size (first_mat_sesParam.mouse)

%mouse : tell us i the encaounter was with female/male ,mouse 
first_mat_sesParam.stim;
size_stim =  size (first_mat_sesParam.stim);

%index : have the session number 
first_mat_sesParam.index;
size_index =  size (first_mat_sesParam.index);

%vocnum : have the number of vocalizations during the session
first_mat_sesParam.vocnum
size_vocnum =  size (first_mat_sesParam.vocnum);