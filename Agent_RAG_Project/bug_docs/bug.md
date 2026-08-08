streamlit.errors.StreamlitAPIException: The default value '尚硅谷-10-RAG.pdf  (未入库)' is not part of the options. Please make sure that every default values also exists in the options.

File "D:\coding\AI-Agent\LangChain_tutorial\Agent_RAG_Project\main.py", line 96, in <module>
    main()
File "D:\coding\AI-Agent\LangChain_tutorial\Agent_RAG_Project\main.py", line 89, in main
    render_kb_manager()
File "D:\coding\AI-Agent\LangChain_tutorial\Agent_RAG_Project\app\ui\kb_manager.py", line 423, in render_kb_manager
    selected_names = st.multiselect(
File "D:\CodingTools\anaconda3\envs\agent_rag\lib\site-packages\streamlit\runtime\metrics_util.py", line 568, in wrapped_func
    result = non_optional_func(*args, **kwargs)
File "D:\CodingTools\anaconda3\envs\agent_rag\lib\site-packages\streamlit\elements\widgets\multiselect.py", line 530, in multiselect
    return self._multiselect(
File "D:\CodingTools\anaconda3\envs\agent_rag\lib\site-packages\streamlit\elements\widgets\multiselect.py", line 601, in _multiselect
    default_values = get_default_indices(indexable_options, default)
File "D:\CodingTools\anaconda3\envs\agent_rag\lib\site-packages\streamlit\elements\lib\options_selector_utils.py", line 139, in get_default_indices
    default_indices = check_and_convert_to_indices(indexable_options, default)
File "D:\CodingTools\anaconda3\envs\agent_rag\lib\site-packages\streamlit\elements\lib\options_selector_utils.py", line 122, in check_and_convert_to_indices
    raise StreamlitAPIException(